"""
ChromaDB 벡터스토어 — builtin_docs.json 기반 동적 문서 관리
- 모든 문서(내장/사용자)를 청킹하여 doc_id 메타데이터와 함께 저장
- 논리 문서 단위로 CRUD 수행 (여러 청크를 하나의 문서로 관리)
- 구 스키마(doc_id 없음) 감지 시 자동 마이그레이션
- MDT 전공별 컬렉션 지원 (neurosurgery / radiation_oncology / neuro_oncology)
"""
import json
import chromadb
from chromadb.config import Settings as ChromaSettings
from collections import defaultdict
from pathlib import Path
from sentence_transformers import SentenceTransformer
from loguru import logger

from core.config import settings

BUILTIN_DOCS_PATH = Path(__file__).parent / "builtin_docs.json"

# MDT 전공별 ChromaDB 컬렉션 이름 매핑
# "radiology" role은 기존 main 컬렉션(brain_tumor_rag) 사용
_SPECIALTY_COLLECTION_NAMES: dict[str, str] = {
    "neurosurgery":       "mdt_neurosurgery",
    "radiation_oncology": "mdt_radiation_oncology",
    "neuro_oncology":     "mdt_neuro_oncology",
}

# 임베딩 모델 토큰 한계(256)를 감안한 안전 청크 크기
# 영어: ~300chars = ~75tokens, 한국어: ~300chars × 1-2 tokens/char = 300-600tokens
# 단락 분할 후 각 단락이 100-200자 수준이므로 300은 안전한 기본값
_CHUNK_SIZE = 300
_CHUNK_OVERLAP = 50


def chunk_text(text: str, chunk_size: int = _CHUNK_SIZE, overlap: int = _CHUNK_OVERLAP) -> list[str]:
    """단락(\n\n) 기준으로 먼저 나누고, 단락이 chunk_size를 초과하면 슬라이딩 윈도로 추가 분할."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    for para in paragraphs:
        if len(para) <= chunk_size:
            chunks.append(para)
        else:
            start = 0
            while start < len(para):
                chunks.append(para[start : start + chunk_size])
                if start + chunk_size >= len(para):
                    break
                start += chunk_size - overlap
    return chunks or [text.strip()]


def _load_builtin_docs() -> list[dict]:
    with BUILTIN_DOCS_PATH.open(encoding="utf-8") as f:
        return json.load(f)


class VectorStore:
    def __init__(self):
        self._client = None
        self._collection = None
        self._embedder = None
        self._specialty_coll: dict[str, any] = {}  # collection_name → collection

    # ── 초기화 헬퍼 ─────────────────────────────────────────────────────────

    def _get_client(self):
        if self._client is None:
            self._client = chromadb.PersistentClient(
                path=str(settings.chroma_path),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        return self._client

    def _get_embedder(self):
        if self._embedder is None:
            self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
        return self._embedder

    def get_collection(self):
        if self._collection is None:
            client = self._get_client()
            self._collection = client.get_or_create_collection(
                name="brain_tumor_rag",
                metadata={"hnsw:space": "cosine"},
            )
            if self._collection.count() == 0:
                self._load_initial_docs()
            elif self._needs_migration():
                logger.info("RAG 컬렉션 스키마 마이그레이션 감지 — 재초기화")
                client.delete_collection("brain_tumor_rag")
                self._collection = client.create_collection(
                    name="brain_tumor_rag", metadata={"hnsw:space": "cosine"}
                )
                self._load_initial_docs()
            else:
                self._sync_builtin_docs()
        return self._collection

    @staticmethod
    def _check_needs_migration(collection) -> bool:
        """doc_id 메타데이터 필드가 없으면 구 스키마로 판단 (컬렉션 공용 헬퍼)."""
        sample = collection.get(limit=1, include=["metadatas"])
        if not sample["ids"]:
            return False
        return "doc_id" not in (sample["metadatas"][0] or {})

    def _needs_migration(self) -> bool:
        return self._check_needs_migration(self._collection)

    def _load_initial_docs(self) -> None:
        docs = _load_builtin_docs()
        embedder = self._get_embedder()
        ids, texts, metas = self._prepare_chunks(docs, builtin=True)
        embeddings = embedder.encode(texts).tolist()
        self._collection.add(documents=texts, ids=ids, metadatas=metas, embeddings=embeddings)
        logger.info(f"RAG 초기 문서 {len(docs)}개 ({len(ids)} 청크) 로드 완료")

    def _sync_builtin_docs(self) -> None:
        """JSON에 추가된 내장 문서만 증분 추가 (기존 문서는 건드리지 않음)."""
        docs = _load_builtin_docs()
        existing = self._collection.get(include=["metadatas"])
        existing_doc_ids = {m.get("doc_id") for m in existing["metadatas"] if m}
        new_docs = [d for d in docs if d["id"] not in existing_doc_ids]
        if not new_docs:
            return
        embedder = self._get_embedder()
        ids, texts, metas = self._prepare_chunks(new_docs, builtin=True)
        embeddings = embedder.encode(texts).tolist()
        self._collection.add(documents=texts, ids=ids, metadatas=metas, embeddings=embeddings)
        logger.info(f"RAG 내장 문서 {len(new_docs)}개 증분 추가")

    @staticmethod
    def _prepare_chunks(
        docs: list[dict],
        builtin: bool = False,
        chunk_size: int = _CHUNK_SIZE,
        overlap: int = _CHUNK_OVERLAP,
    ) -> tuple[list[str], list[str], list[dict]]:
        """docs 목록을 청킹하여 (ids, texts, metadatas) 반환."""
        ids, texts, metas = [], [], []
        for doc in docs:
            chunks = chunk_text(doc["text"], chunk_size=chunk_size, overlap=overlap)
            total = len(chunks)
            for i, chunk in enumerate(chunks):
                chunk_id = f"{doc['id']}_c{i}" if total > 1 else doc["id"]
                meta = {
                    **doc.get("metadata", {}),
                    "doc_id": doc["id"],
                    "chunk_index": i,
                    "total_chunks": total,
                    "builtin": builtin,
                }
                ids.append(chunk_id)
                texts.append(chunk)
                metas.append(meta)
        return ids, texts, metas

    # ── 쿼리 ────────────────────────────────────────────────────────────────

    def query(self, query_text: str, n_results: int = 3, label_filter: str = None) -> list[str]:
        collection = self.get_collection()
        embedder = self._get_embedder()
        query_emb = embedder.encode([query_text]).tolist()

        where = None
        if label_filter:
            where = {
                "$or": [
                    {"label": {"$eq": label_filter}},
                    {"label": {"$eq": "general"}},
                ]
            }

        results = collection.query(
            query_embeddings=query_emb,
            n_results=min(n_results, collection.count()),
            where=where,
        )
        return results["documents"][0] if results["documents"] else []

    # ── MDT 전공별 컬렉션 ───────────────────────────────────────────────────────

    def _load_specialty_docs(self, collection, specialty_role: str) -> None:
        """specialty 메타데이터가 일치하는 builtin_docs만 컬렉션에 로드."""
        docs = _load_builtin_docs()
        specialty_docs = [
            d for d in docs
            if d.get("metadata", {}).get("specialty") == specialty_role
        ]
        if not specialty_docs:
            logger.warning(f"전공 '{specialty_role}' 전용 문서 없음")
            return
        embedder = self._get_embedder()
        ids, texts, metas = self._prepare_chunks(specialty_docs, builtin=True)
        embeddings = embedder.encode(texts).tolist()
        collection.add(documents=texts, ids=ids, metadatas=metas, embeddings=embeddings)
        logger.info(
            f"MDT 전공 RAG [{specialty_role}]: {len(specialty_docs)}개 문서 "
            f"({len(ids)} 청크) 로드 완료"
        )

    def get_specialty_collection(self, role: str):
        """MDT 전공별 ChromaDB 컬렉션 반환. radiology 또는 미정의 role은 None 반환."""
        collection_name = _SPECIALTY_COLLECTION_NAMES.get(role)
        if not collection_name:
            return None

        if collection_name not in self._specialty_coll:
            client = self._get_client()
            coll = client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            if coll.count() == 0:
                self._load_specialty_docs(coll, role)
            elif self._needs_migration_for(coll):
                logger.info(f"전공 컬렉션 [{collection_name}] 마이그레이션")
                client.delete_collection(collection_name)
                coll = client.create_collection(
                    name=collection_name, metadata={"hnsw:space": "cosine"}
                )
                self._load_specialty_docs(coll, role)
            else:
                self._sync_specialty_docs(coll, role)
            self._specialty_coll[collection_name] = coll

        return self._specialty_coll[collection_name]

    def _needs_migration_for(self, collection) -> bool:
        return self._check_needs_migration(collection)

    def _sync_specialty_docs(self, collection, role: str) -> None:
        docs = _load_builtin_docs()
        specialty_docs = [d for d in docs if d.get("metadata", {}).get("specialty") == role]
        existing = collection.get(include=["metadatas"])
        existing_ids = {m.get("doc_id") for m in existing["metadatas"] if m}
        new_docs = [d for d in specialty_docs if d["id"] not in existing_ids]
        if not new_docs:
            return
        embedder = self._get_embedder()
        ids, texts, metas = self._prepare_chunks(new_docs, builtin=True)
        embeddings = embedder.encode(texts).tolist()
        collection.add(documents=texts, ids=ids, metadatas=metas, embeddings=embeddings)
        logger.info(f"전공 RAG [{role}]: {len(new_docs)}개 증분 추가")

    def query_specialty(self, role: str, query_text: str, n_results: int = 2) -> list[str]:
        """
        MDT 전공별 RAG 쿼리.
        - radiology / 미정의 role → 메인 brain_tumor_rag 컬렉션 fallback
        - 전공 컬렉션이 비어 있으면 메인 컬렉션 fallback
        """
        coll = self.get_specialty_collection(role)
        if coll is None or coll.count() == 0:
            return self.query(query_text, n_results=n_results)

        embedder = self._get_embedder()
        q_emb = embedder.encode([query_text]).tolist()
        results = coll.query(
            query_embeddings=q_emb,
            n_results=min(n_results, coll.count()),
        )
        docs = results["documents"][0] if results["documents"] else []
        return docs if docs else self.query(query_text, n_results=n_results)

    def query_synthesis(
        self,
        query_text: str,
        n_results_main: int = 2,
        n_results_specialty: int = 1,
    ) -> list[str]:
        """
        MDT Synthesis용 통합 RAG 조회.
        단일 임베딩으로 메인 컬렉션 + 3개 전공 컬렉션을 쿼리 (encode() 1회).
        결과는 텍스트 기준으로 중복 제거 후 순서 유지.
        """
        embedder = self._get_embedder()
        q_emb = embedder.encode([query_text]).tolist()

        seen: set[str] = set()
        docs: list[str] = []

        # 메인 컬렉션 (일반 가이드라인)
        main_coll = self.get_collection()
        main_res = main_coll.query(
            query_embeddings=q_emb,
            n_results=min(n_results_main, main_coll.count()),
        )
        for doc in (main_res["documents"][0] if main_res["documents"] else []):
            if doc not in seen:
                seen.add(doc)
                docs.append(doc)

        # 전공별 컬렉션 (신경외과 / 방사선종양학과 / 신경종양내과)
        for role in ("neurosurgery", "radiation_oncology", "neuro_oncology"):
            coll = self.get_specialty_collection(role)
            if coll is None or coll.count() == 0:
                continue
            sp_res = coll.query(
                query_embeddings=q_emb,
                n_results=min(n_results_specialty, coll.count()),
            )
            for doc in (sp_res["documents"][0] if sp_res["documents"] else []):
                if doc not in seen:
                    seen.add(doc)
                    docs.append(doc)

        return docs

    # ── 문서 관리 API ────────────────────────────────────────────────────────

    def add_document(
        self,
        doc_id: str,
        text: str,
        metadata: dict,
        chunk_size: int = _CHUNK_SIZE,
        overlap: int = _CHUNK_OVERLAP,
    ) -> int:
        """텍스트를 청킹 후 임베딩. 같은 doc_id 기존 청크 모두 삭제 후 재추가. 저장된 청크 수 반환."""
        old_ids = self._get_chunk_ids(doc_id)
        if old_ids:
            self.get_collection().delete(ids=old_ids)

        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        total = len(chunks)
        ids = [f"{doc_id}_c{i}" if total > 1 else doc_id for i in range(total)]
        metas = [
            {**metadata, "doc_id": doc_id, "chunk_index": i, "total_chunks": total, "builtin": False}
            for i in range(total)
        ]
        embedder = self._get_embedder()
        embeddings = embedder.encode(chunks).tolist()
        self.get_collection().upsert(ids=ids, documents=chunks, metadatas=metas, embeddings=embeddings)
        logger.info(f"RAG 문서 추가/갱신: {doc_id} ({total} 청크)")
        return total

    def add_documents_bulk(
        self,
        docs: list[dict],
        chunk_size: int = _CHUNK_SIZE,
        overlap: int = _CHUNK_OVERLAP,
    ) -> int:
        """논리 문서 목록 일괄 추가. 추가된 논리 문서 개수 반환."""
        if not docs:
            return 0
        collection = self.get_collection()
        for doc in docs:
            old_ids = self._get_chunk_ids(doc["id"])
            if old_ids:
                collection.delete(ids=old_ids)
        embedder = self._get_embedder()
        ids, texts, metas = self._prepare_chunks(
            docs, builtin=False, chunk_size=chunk_size, overlap=overlap
        )
        embeddings = embedder.encode(texts).tolist()
        collection.upsert(ids=ids, documents=texts, metadatas=metas, embeddings=embeddings)
        logger.info(f"RAG 문서 일괄 추가: {len(docs)}개 ({len(ids)} 청크)")
        return len(docs)

    def _get_chunk_ids(self, doc_id: str) -> list[str]:
        """doc_id에 해당하는 모든 청크 ID 반환."""
        result = self.get_collection().get(where={"doc_id": {"$eq": doc_id}}, include=[])
        return result["ids"]

    def delete_document(self, doc_id: str) -> bool:
        """doc_id의 모든 청크 삭제. 존재하면 True, 없으면 False 반환."""
        chunk_ids = self._get_chunk_ids(doc_id)
        if not chunk_ids:
            return False
        self.get_collection().delete(ids=chunk_ids)
        logger.info(f"RAG 문서 삭제: {doc_id} ({len(chunk_ids)} 청크)")
        return True

    def list_documents(self, label_filter: str | None = None) -> list[dict]:
        """논리 문서 목록 반환. 청크를 doc_id 기준으로 그룹화."""
        collection = self.get_collection()
        where = {"label": {"$eq": label_filter}} if label_filter else None
        result = collection.get(where=where, include=["documents", "metadatas"])

        groups: dict[str, list] = defaultdict(list)
        for chunk_id, text, meta in zip(result["ids"], result["documents"], result["metadatas"]):
            orig = meta.get("doc_id", chunk_id)
            groups[orig].append((meta.get("chunk_index", 0), text, meta))

        docs = []
        for orig_id, chunks in groups.items():
            chunks.sort(key=lambda x: x[0])
            first_text = chunks[0][1]
            meta0 = chunks[0][2]
            clean_meta = {
                k: v for k, v in meta0.items()
                if k not in ("doc_id", "chunk_index", "total_chunks", "builtin")
            }
            docs.append({
                "id": orig_id,
                "text_preview": first_text[:120] + ("…" if len(first_text) > 120 else ""),
                "metadata": clean_meta,
                "is_builtin": bool(meta0.get("builtin", False)),
                "chunk_count": len(chunks),
            })
        return docs

    def get_document(self, doc_id: str) -> dict | None:
        """논리 문서 전체 텍스트 반환 (청크 조합). 없으면 None."""
        result = self.get_collection().get(
            where={"doc_id": {"$eq": doc_id}},
            include=["documents", "metadatas"],
        )
        if not result["ids"]:
            return None
        combined = sorted(
            zip(result["metadatas"], result["documents"]),
            key=lambda x: x[0].get("chunk_index", 0),
        )
        full_text = "\n\n".join(d for _, d in combined)
        meta0 = combined[0][0]
        clean_meta = {
            k: v for k, v in meta0.items()
            if k not in ("doc_id", "chunk_index", "total_chunks", "builtin")
        }
        return {
            "id": doc_id,
            "text": full_text,
            "metadata": clean_meta,
            "is_builtin": bool(meta0.get("builtin", False)),
            "chunk_count": len(combined),
        }

    def document_count(self) -> int:
        """논리 문서 수 반환 (청크 수 아님)."""
        result = self.get_collection().get(include=["metadatas"])
        unique_ids = {m.get("doc_id") for m in result["metadatas"] if m and "doc_id" in m}
        return len(unique_ids)


# 싱글턴
vector_store = VectorStore()
