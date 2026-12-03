"""
RAG 문서 관리 API
GET    /api/rag/documents                   — 전체 문서 목록
GET    /api/rag/documents/{doc_id}          — 단건 전체 조회
POST   /api/rag/documents                   — 텍스트 직접 추가
POST   /api/rag/documents/upload            — .txt 파일 업로드 (자동 청킹)
PUT    /api/rag/documents/{doc_id}          — 텍스트 수정 (upsert)
DELETE /api/rag/documents/{doc_id}          — 단건 삭제
"""
import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, UploadFile, File
from pydantic import BaseModel, Field

from rag.vector_store import vector_store

router = APIRouter(prefix="/api/rag", tags=["rag-documents"])

VALID_LABELS = {"GLI", "MEN", "MET", "general"}


# ── 스키마 ────────────────────────────────────────────────────────────────────

class DocumentIn(BaseModel):
    id: str | None = Field(None, description="생략 시 UUID 자동 생성")
    text: str = Field(..., min_length=10, description="문서 본문")
    label: Literal["GLI", "MEN", "MET", "general"] = Field(
        ..., description="종양 유형 레이블"
    )
    category: str = Field("custom", description="문서 카테고리 (예: treatment, mri_features)")


class DocumentOut(BaseModel):
    id: str
    text_preview: str
    metadata: dict
    is_builtin: bool
    chunk_count: int = 1


class DocumentDetail(BaseModel):
    id: str
    text: str
    metadata: dict
    is_builtin: bool
    chunk_count: int = 1


class AddResult(BaseModel):
    added: int
    ids: list[str]


# ── 엔드포인트 ────────────────────────────────────────────────────────────────

@router.get("/documents", response_model=list[DocumentOut], summary="문서 목록 조회")
async def list_documents(
    label: Annotated[str | None, Query(description="GLI | MEN | MET | general")] = None,
):
    if label and label not in VALID_LABELS:
        raise HTTPException(status_code=422, detail=f"label은 {VALID_LABELS} 중 하나여야 합니다.")
    return vector_store.list_documents(label_filter=label)


@router.get("/documents/{doc_id}", response_model=DocumentDetail, summary="단건 전체 조회")
async def get_document(doc_id: str):
    doc = vector_store.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"문서를 찾을 수 없습니다: {doc_id}")
    return doc


@router.post("/documents", response_model=AddResult, status_code=201, summary="텍스트 직접 추가")
async def add_document(body: DocumentIn):
    doc_id = body.id or f"custom_{uuid.uuid4().hex[:8]}"
    metadata = {"label": body.label, "category": body.category, "source": "api"}
    chunk_count = vector_store.add_document(doc_id, body.text, metadata)
    return AddResult(added=chunk_count, ids=[doc_id])


@router.post(
    "/documents/upload",
    response_model=AddResult,
    status_code=201,
    summary=".txt 파일 업로드 (자동 청킹)",
)
async def upload_document(
    file: Annotated[UploadFile, File(description=".txt 파일만 허용")],
    label: Annotated[Literal["GLI", "MEN", "MET", "general"], Query()],
    category: Annotated[str, Query()] = "custom",
    chunk_size: Annotated[int, Query(ge=100, le=2000)] = 400,
    overlap: Annotated[int, Query(ge=0, le=200)] = 60,
):
    if not (file.filename or "").lower().endswith(".txt"):
        raise HTTPException(status_code=415, detail=".txt 파일만 업로드 가능합니다.")

    raw = await file.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="replace")

    if len(text.strip()) < 10:
        raise HTTPException(status_code=422, detail="파일 내용이 너무 짧습니다.")

    stem = (file.filename or "doc").rsplit(".", 1)[0]
    metadata = {
        "label": label,
        "category": category,
        "source": "upload",
        "filename": file.filename,
    }
    chunk_count = vector_store.add_document(stem, text, metadata, chunk_size=chunk_size, overlap=overlap)
    return AddResult(added=chunk_count, ids=[stem])


@router.put("/documents/{doc_id}", response_model=AddResult, summary="문서 텍스트 수정 (upsert)")
async def update_document(doc_id: str, body: DocumentIn):
    metadata = {"label": body.label, "category": body.category, "source": "api"}
    chunk_count = vector_store.add_document(doc_id, body.text, metadata)
    return AddResult(added=chunk_count, ids=[doc_id])


@router.delete("/documents/{doc_id}", status_code=204, summary="문서 삭제")
async def delete_document(doc_id: str):
    doc = vector_store.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"문서를 찾을 수 없습니다: {doc_id}")
    if doc["is_builtin"]:
        raise HTTPException(
            status_code=403,
            detail="내장 WHO CNS 문서는 삭제할 수 없습니다. 사용자 추가 문서만 삭제 가능합니다.",
        )
    vector_store.delete_document(doc_id)
