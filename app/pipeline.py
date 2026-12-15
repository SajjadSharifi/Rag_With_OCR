import hashlib
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from app.chunker import StructureAwareChunker
from app.config import settings
from app.embedder import PersianEmbeddingService
from app.normalizer import normalize_for_search
from app.parser import DocumentParser, SUPPORTED_EXTENSIONS
from app.vector_store import QdrantVectorStore

logger = logging.getLogger(__name__)


@dataclass
class IngestResult:
    doc_id: str
    status: str  # "indexed" | "skipped" | "failed"
    version: int
    chunks_count: int
    allowed_roles: list[str]
    message: str = ""


@dataclass
class SearchHit:
    source_label: str  # e.g., "[S1]" for safe LLM citation
    doc_id: str
    file_name: str
    version: int
    page_number: int
    section_title: str
    retrieval_score: float
    rerank_score: float
    text: str


@dataclass
class SearchResponse:
    query: str
    normalized_query: str
    has_sufficient_evidence: bool
    hits: list[SearchHit]
    latency_ms: dict[str, float]


class RAGPipeline:
    """
    Coordinates incremental ingestion and secure RBAC-filtered hybrid retrieval.
    Designed as a single reusable engine for both CLI/Colab tests and FastAPI.
    """

    def __init__(self) -> None:
        self.parser = DocumentParser()
        self.chunker = StructureAwareChunker()
        self.embedder = PersianEmbeddingService()
        self.vector_store = QdrantVectorStore()

    @staticmethod
    def compute_sha256(file_path: Path) -> str:
        hasher = hashlib.sha256()
        with file_path.open("rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                hasher.update(block)
        return hasher.hexdigest()

    def infer_roles_from_path(self, file_path: Path, base_dir: Path) -> list[str]:
        """Infers RBAC roles from top-level folder under docs/ with deny-by-default fallback."""
        rel_parts = file_path.relative_to(base_dir).parts
        if len(rel_parts) >= 2:
            top_folder = rel_parts[0].lower()
            if top_folder in settings.folder_role_map:
                return settings.folder_role_map[top_folder]
        return settings.default_restricted_roles

    def ingest_file(
        self,
        file_path: Path,
        doc_id: str,
        allowed_roles: list[str],
        force: bool = False,
    ) -> IngestResult:
        try:
            file_hash = self.compute_sha256(file_path)
            existing_hash, current_version = self.vector_store.get_document_state(doc_id)

            # Incremental update: skip unchanged files unless forced
            if not force and existing_hash == file_hash:
                logger.info("Skipping unchanged document: %s (v%d)", doc_id, current_version)
                return IngestResult(
                    doc_id=doc_id,
                    status="skipped",
                    version=current_version,
                    chunks_count=0,
                    allowed_roles=allowed_roles,
                    message="File hash unchanged.",
                )

            pages = self.parser.parse(file_path)
            if not pages:
                return IngestResult(
                    doc_id=doc_id,
                    status="failed",
                    version=current_version,
                    chunks_count=0,
                    allowed_roles=allowed_roles,
                    message="No readable text extracted from document.",
                )

            chunks = self.chunker.chunk_pages(pages)
            if not chunks:
                return IngestResult(
                    doc_id=doc_id,
                    status="failed",
                    version=current_version,
                    chunks_count=0,
                    allowed_roles=allowed_roles,
                    message="Chunker produced zero chunks.",
                )

            embeddings = self.embedder.encode([c.search_text for c in chunks])
            new_version = current_version + 1
            count = self.vector_store.upsert_document_version(
                doc_id=doc_id,
                file_name=file_path.name,
                file_hash=file_hash,
                version=new_version,
                allowed_roles=allowed_roles,
                chunks=chunks,
                embeddings=embeddings,
            )

            logger.info("Indexed %s as v%d (%d chunks, roles=%s)", doc_id, new_version, count, allowed_roles)
            return IngestResult(
                doc_id=doc_id,
                status="indexed",
                version=new_version,
                chunks_count=count,
                allowed_roles=allowed_roles,
            )

        except Exception as exc:
            logger.exception("Failed to ingest %s", doc_id)
            return IngestResult(
                doc_id=doc_id,
                status="failed",
                version=0,
                chunks_count=0,
                allowed_roles=allowed_roles,
                message=str(exc),
            )

    def ingest_directory(self, docs_dir: Path | None = None, force: bool = False) -> list[IngestResult]:
        root = docs_dir or settings.docs_dir
        if not root.exists():
            raise FileNotFoundError(f"Docs directory not found: {root}")

        results: list[IngestResult] = []
        files = sorted(
            p for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        for file_path in files:
            doc_id = str(file_path.relative_to(root).as_posix())
            roles = self.infer_roles_from_path(file_path, root)
            results.append(self.ingest_file(file_path, doc_id, roles, force=force))

        return results

    def search(
        self,
        query: str,
        user_roles: list[str],
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> SearchResponse:
        t0 = time.perf_counter()
        normalized_query = normalize_for_search(query)
        k = top_k or settings.top_k
        threshold = settings.min_rerank_score if min_score is None else min_score

        if not normalized_query or not user_roles:
            return SearchResponse(
                query=query,
                normalized_query=normalized_query,
                has_sufficient_evidence=False,
                hits=[],
                latency_ms={"total": round((time.perf_counter() - t0) * 1000, 2)},
            )

        # 1. Encode query (Dense + Sparse)
        t_emb = time.perf_counter()
        query_emb = self.embedder.encode([normalized_query])[0]
        emb_ms = (time.perf_counter() - t_emb) * 1000

        # 2. Pre-filtered hybrid retrieval in Qdrant
        t_ret = time.perf_counter()
        candidates = self.vector_store.hybrid_search(
            query_embedding=query_emb,
            user_roles=user_roles,
            limit=settings.prefetch_limit,
        )
        ret_ms = (time.perf_counter() - t_ret) * 1000

        if not candidates:
            return SearchResponse(
                query=query,
                normalized_query=normalized_query,
                has_sufficient_evidence=False,
                hits=[],
                latency_ms={
                    "embed": round(emb_ms, 2),
                    "retrieve": round(ret_ms, 2),
                    "rerank": 0.0,
                    "total": round((time.perf_counter() - t0) * 1000, 2),
                },
            )

        # 3. Cross-encoder reranking
        t_rerank = time.perf_counter()
        rerank_scores = self.embedder.rerank(
            query=normalized_query,
            passages=[c.display_text for c in candidates],
        )
        rerank_ms = (time.perf_counter() - t_rerank) * 1000

        scored = sorted(
            zip(candidates, rerank_scores),
            key=lambda pair: pair[1],
            reverse=True,
        )

        # 4. Apply confidence threshold to prevent LLM hallucination on weak matches
        hits: list[SearchHit] = []
        for candidate, score in scored[:k]:
            if score < threshold:
                continue
            hits.append(
                SearchHit(
                    source_label=f"[S{len(hits) + 1}]",
                    doc_id=candidate.doc_id,
                    file_name=candidate.file_name,
                    version=candidate.version,
                    page_number=candidate.page_number,
                    section_title=candidate.section_title,
                    retrieval_score=round(candidate.retrieval_score, 4),
                    rerank_score=round(score, 4),
                    text=candidate.display_text,
                )
            )

        total_ms = (time.perf_counter() - t0) * 1000
        return SearchResponse(
            query=query,
            normalized_query=normalized_query,
            has_sufficient_evidence=len(hits) > 0,
            hits=hits,
            latency_ms={
                "embed": round(emb_ms, 2),
                "retrieve": round(ret_ms, 2),
                "rerank": round(rerank_ms, 2),
                "total": round(total_ms, 2),
            },
        )

    def sync_permissions(self, doc_id: str, allowed_roles: list[str]) -> None:
        self.vector_store.sync_document_roles(doc_id=doc_id, allowed_roles=allowed_roles)

    @staticmethod
    def build_llm_context(response: SearchResponse) -> str:
        """
        Formats retrieved chunks with explicit citation tags ([S1], [S2], ...)
        ready to be injected into the .NET Core Backend prompt for vLLM.
        """
        if not response.has_sufficient_evidence:
            return ""

        blocks = []
        for hit in response.hits:
            header = (
                f"{hit.source_label} سند: {hit.file_name} | "
                f"صفحه: {hit.page_number} | بخش: {hit.section_title}"
            )
            blocks.append(f"{header}\n{hit.text}")
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def to_dict(obj) -> dict:
        return asdict(obj)