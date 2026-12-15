import os
from dataclasses import dataclass, field
from pathlib import Path
import torch


@dataclass(frozen=True)
class Settings:
    # Base directories
    base_dir: Path = Path(__file__).resolve().parent.parent
    docs_dir: Path = Path(os.getenv("DOCS_DIR", str(Path(__file__).resolve().parent.parent / "docs")))

    # Qdrant connection: set QDRANT_URL in production; leave empty for local file mode (Colab/dev)
    qdrant_url: str | None = os.getenv("QDRANT_URL")
    qdrant_api_key: str | None = os.getenv("QDRANT_API_KEY")
    qdrant_local_path: str = os.getenv("QDRANT_LOCAL_PATH", "./qdrant_local")
    collection_name: str = os.getenv("QDRANT_COLLECTION", "org_knowledge_base")

    # Models (multilingual with strong Persian support)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    reranker_model: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    use_fp16: bool = torch.cuda.is_available()

    # Document parsing: Docling (best for tables/structure) with optional PyMuPDF fallback
    use_docling: bool = os.getenv("USE_DOCLING", "true").lower() == "true"

    # Structure-aware chunking parameters (character-based)
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))

    # Retrieval & reranking parameters
    prefetch_limit: int = int(os.getenv("PREFETCH_LIMIT", "20"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    min_rerank_score: float = float(os.getenv("MIN_RERANK_SCORE", "0.35"))

    # Internal service-to-service API key (for .NET Core Backend)
    internal_api_key: str = os.getenv("INTERNAL_API_KEY", "dev-internal-secret-change-me")

    # Default folder-to-role mapping for local/Colab ingestion tests
    folder_role_map: dict[str, list[str]] = field(
        default_factory=lambda: {
            "public": ["employee", "finance", "manager"],
            "finance": ["finance", "manager"],
            "manager": ["manager"],
        }
    )
    # Deny-by-default roles if a file has no recognized folder mapping
    default_restricted_roles: list[str] = field(default_factory=lambda: ["manager"])


settings = Settings()