"""
단위 테스트: RAG 문서 관리 API (rag_routes.py + vector_store.py)
"""
from unittest.mock import MagicMock, patch
import pytest

from rag.vector_store import chunk_text


# ── chunk_text ────────────────────────────────────────────────────────────────

class TestChunkText:
    def test_short_text_returns_single_chunk(self):
        result = chunk_text("Hello world.", chunk_size=400, overlap=60)
        assert result == ["Hello world."]

    def test_paragraph_split(self):
        text = "First paragraph.\n\nSecond paragraph."
        result = chunk_text(text, chunk_size=400)
        assert result == ["First paragraph.", "Second paragraph."]

    def test_long_paragraph_is_split(self):
        long_para = "A" * 900
        result = chunk_text(long_para, chunk_size=400, overlap=50)
        assert len(result) > 1
        assert all(len(c) <= 400 for c in result)

    def test_overlap_causes_content_repetition(self):
        long_para = "X" * 500
        result = chunk_text(long_para, chunk_size=300, overlap=100)
        assert len(result) >= 2

    def test_empty_paragraphs_filtered(self):
        text = "Para1.\n\n\n\n   \n\nPara2."
        result = chunk_text(text, chunk_size=400)
        assert len(result) == 2


# ── VectorStore mock 테스트 ───────────────────────────────────────────────────

class TestVectorStoreDocumentMethods:
    """ChromaDB 없이 메서드 로직 검증"""

    def _make_store_with_mock_collection(self, n_embeddings: int = 1):
        from rag.vector_store import VectorStore
        store = VectorStore.__new__(VectorStore)
        store._client = None
        store._collection = MagicMock()
        store._embedder = MagicMock()
        # encode()는 numpy 배열을 반환하므로 .tolist()가 필요한 MagicMock 사용
        enc_result = MagicMock()
        enc_result.tolist.return_value = [[0.1] * 384] * n_embeddings
        store._embedder.encode.return_value = enc_result
        # get() 기본 반환값 — _get_chunk_ids가 빈 리스트를 반환하도록
        store._collection.get.return_value = {"ids": [], "documents": [], "metadatas": []}
        return store

    def test_add_document_calls_upsert(self):
        store = self._make_store_with_mock_collection()
        store.add_document("doc_1", "Some text.", {"label": "GLI", "category": "custom"})
        store._collection.upsert.assert_called_once()
        args = store._collection.upsert.call_args[1]
        # 단일 청크 → 접미사 없이 원본 id 사용
        assert args["ids"] == ["doc_1"]
        assert args["documents"] == ["Some text."]

    def test_delete_document_existing_returns_true(self):
        store = self._make_store_with_mock_collection()
        store._collection.get.return_value = {"ids": ["doc_1_c0"], "documents": [], "metadatas": []}
        result = store.delete_document("doc_1")
        assert result is True
        store._collection.delete.assert_called_once_with(ids=["doc_1_c0"])

    def test_delete_document_missing_returns_false(self):
        store = self._make_store_with_mock_collection()
        # 기본값 {"ids": []} 이미 설정됨
        result = store.delete_document("nonexistent")
        assert result is False
        store._collection.delete.assert_not_called()

    def test_list_documents_no_filter(self):
        store = self._make_store_with_mock_collection()
        store._collection.get.return_value = {
            "ids": ["doc_1", "doc_2"],
            "documents": ["Text one.", "Text two."],
            "metadatas": [
                {"label": "GLI", "category": "custom",
                 "doc_id": "doc_1", "chunk_index": 0, "total_chunks": 1, "builtin": False},
                {"label": "general", "category": "radiology",
                 "doc_id": "doc_2", "chunk_index": 0, "total_chunks": 1, "builtin": True},
            ],
        }
        docs = store.list_documents()
        assert len(docs) == 2
        assert docs[0]["id"] == "doc_1"
        assert "is_builtin" in docs[0]
        assert "chunk_count" in docs[0]
        assert docs[0]["chunk_count"] == 1
        assert docs[1]["is_builtin"] is True

    def test_get_document_returns_none_when_missing(self):
        store = self._make_store_with_mock_collection()
        # 기본값 {"ids": []} 이미 설정됨
        assert store.get_document("missing") is None

    def test_get_document_returns_assembled_text(self):
        store = self._make_store_with_mock_collection()
        store._collection.get.return_value = {
            "ids": ["doc_1_c0", "doc_1_c1"],
            "documents": ["First chunk.", "Second chunk."],
            "metadatas": [
                {"label": "GLI", "category": "custom",
                 "doc_id": "doc_1", "chunk_index": 0, "total_chunks": 2, "builtin": False},
                {"label": "GLI", "category": "custom",
                 "doc_id": "doc_1", "chunk_index": 1, "total_chunks": 2, "builtin": False},
            ],
        }
        doc = store.get_document("doc_1")
        assert doc is not None
        assert doc["id"] == "doc_1"
        assert doc["chunk_count"] == 2
        assert "First chunk." in doc["text"]
        assert "Second chunk." in doc["text"]
        assert doc["is_builtin"] is False

    def test_add_documents_bulk_returns_count(self):
        store = self._make_store_with_mock_collection(n_embeddings=3)
        docs = [
            {"id": f"d{i}", "text": f"Text {i}", "metadata": {"label": "MET", "category": "c"}}
            for i in range(3)
        ]
        count = store.add_documents_bulk(docs)
        assert count == 3
        store._collection.upsert.assert_called_once()

    def test_add_documents_bulk_empty_returns_zero(self):
        store = self._make_store_with_mock_collection()
        count = store.add_documents_bulk([])
        assert count == 0
        store._collection.upsert.assert_not_called()


# ── RAG 라우터 엔드포인트 테스트 ──────────────────────────────────────────────

class TestRagRouterEndpoints:
    """FastAPI TestClient 기반 — VectorStore 싱글턴 모킹"""

    @pytest.fixture()
    def client(self):
        from fastapi.testclient import TestClient
        import api.rag_routes as mod

        mock_vs = MagicMock()
        mock_vs.list_documents.return_value = [
            {
                "id": "doc_1",
                "text_preview": "Sample…",
                "metadata": {"label": "GLI", "category": "custom"},
                "is_builtin": False,
                "chunk_count": 1,
            }
        ]
        mock_vs.get_document.return_value = {
            "id": "doc_1",
            "text": "Full text.",
            "metadata": {"label": "GLI", "category": "custom"},
            "is_builtin": False,
            "chunk_count": 1,
        }
        mock_vs.add_document.return_value = 1   # 청크 1개
        mock_vs.delete_document.return_value = True

        with patch.object(mod, "vector_store", mock_vs):
            from fastapi import FastAPI
            app = FastAPI()
            app.include_router(mod.router)
            yield TestClient(app), mock_vs

    def test_list_documents_ok(self, client):
        tc, _ = client
        resp = tc.get("/api/rag/documents")
        assert resp.status_code == 200
        assert resp.json()[0]["id"] == "doc_1"

    def test_list_documents_invalid_label(self, client):
        tc, _ = client
        resp = tc.get("/api/rag/documents?label=INVALID")
        assert resp.status_code == 422

    def test_get_document_ok(self, client):
        tc, _ = client
        resp = tc.get("/api/rag/documents/doc_1")
        assert resp.status_code == 200
        assert resp.json()["text"] == "Full text."

    def test_get_document_not_found(self, client):
        tc, mock_vs = client
        mock_vs.get_document.return_value = None
        resp = tc.get("/api/rag/documents/missing")
        assert resp.status_code == 404

    def test_add_document_ok(self, client):
        tc, mock_vs = client
        resp = tc.post(
            "/api/rag/documents",
            json={"text": "New document text here.", "label": "MEN", "category": "treatment"},
        )
        assert resp.status_code == 201
        assert resp.json()["added"] == 1
        mock_vs.add_document.assert_called_once()

    def test_add_document_invalid_label(self, client):
        tc, _ = client
        resp = tc.post(
            "/api/rag/documents",
            json={"text": "Some text here.", "label": "UNKNOWN"},
        )
        assert resp.status_code == 422

    def test_upload_txt_ok(self, client):
        tc, mock_vs = client
        mock_vs.add_document.return_value = 2   # 2 청크
        content = b"Paragraph one.\n\nParagraph two."
        resp = tc.post(
            "/api/rag/documents/upload?label=GLI&category=custom",
            files={"file": ("test.txt", content, "text/plain")},
        )
        assert resp.status_code == 201
        # 업로드는 add_document를 직접 호출해야 함 (add_documents_bulk 아님)
        mock_vs.add_document.assert_called_once()
        assert resp.json()["ids"] == ["test"]   # stem of "test.txt"

    def test_upload_non_txt_rejected(self, client):
        tc, _ = client
        resp = tc.post(
            "/api/rag/documents/upload?label=GLI",
            files={"file": ("test.pdf", b"%PDF", "application/pdf")},
        )
        assert resp.status_code == 415

    def test_delete_document_ok(self, client):
        tc, mock_vs = client
        resp = tc.delete("/api/rag/documents/doc_1")
        assert resp.status_code == 204
        mock_vs.delete_document.assert_called_once_with("doc_1")

    def test_delete_builtin_document_forbidden(self, client):
        tc, mock_vs = client
        mock_vs.get_document.return_value = {
            "id": "gli_def",
            "text": "...",
            "metadata": {},
            "is_builtin": True,
            "chunk_count": 3,
        }
        resp = tc.delete("/api/rag/documents/gli_def")
        assert resp.status_code == 403
        mock_vs.delete_document.assert_not_called()
