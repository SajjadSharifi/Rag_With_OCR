import logging
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from app.config import settings
from app.pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="Internal Persian RAG Service", version="1.0.0")
pipeline = RAGPipeline()


def verify_internal_api_key(
    x_internal_api_key: Annotated[str | None, Header()] = None,
) -> None:
    """Restricts access to trusted internal callers (i.e., .NET Core Backend)."""
    if x_internal_api_key != settings.internal_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid internal API key.",
        )


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    user_roles: list[str] = Field(..., min_length=1)
    top_k: int = Field(default=settings.top_k, ge=1, le=20)
    min_score: float = Field(default=settings.min_rerank_score, ge=0.0, le=1.0)


class IngestFileRequest(BaseModel):
    doc_id: str = Field(..., min_length=1)
    relative_path: str = Field(..., min_length=1)
    allowed_roles: list[str] = Field(..., min_length=1)
    force: bool = False


class SyncPermissionsRequest(BaseModel):
    doc_id: str = Field(..., min_length=1)
    allowed_roles: list[str] = Field(..., min_length=1)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/internal/search", dependencies=[Depends(verify_internal_api_key)])
def internal_search(req: SearchRequest) -> dict:
    res = pipeline.search(
        query=req.query,
        user_roles=req.user_roles,
        top_k=req.top_k,
        min_score=req.min_score,
    )
    data = pipeline.to_dict(res)
    data["formatted_context"] = pipeline.build_llm_context(res)
    return data


@app.post("/internal/ingest", dependencies=[Depends(verify_internal_api_key)])
def internal_ingest(req: IngestFileRequest) -> dict:
    # Prevent path traversal outside the configured docs directory
    root = settings.docs_dir.resolve()
    target = (root / req.relative_path).resolve()
    if not str(target).startswith(str(root)) or not target.is_file():
        raise HTTPException(status_code=400, detail="Invalid or missing file path.")

    result = pipeline.ingest_file(
        file_path=target,
        doc_id=req.doc_id,
        allowed_roles=req.allowed_roles,
        force=req.force,
    )
    return pipeline.to_dict(result)


@app.post("/internal/permissions/sync", dependencies=[Depends(verify_internal_api_key)])
def sync_permissions(req: SyncPermissionsRequest) -> dict[str, str]:
    pipeline.sync_permissions(doc_id=req.doc_id, allowed_roles=req.allowed_roles)
    return {"status": "updated", "doc_id": req.doc_id}