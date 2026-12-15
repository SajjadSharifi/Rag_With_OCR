import logging
import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from app.chunker import TextChunk
from app.config import settings
from app.embedder import HybridEmbedding

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    doc_id: str
    file_name: str
    version: int
    page_number: int
    section_title: str
    chunk_index: int
    allowed_roles: list[str]
    display_text: str
    retrieval_score: float


class QdrantVectorStore:
    """
    Manages Qdrant storage with hybrid Dense+Sparse vectors, mandatory RBAC
    pre-filtering, and zero-downtime document version replacement.
    """

    def __init__(self) -> None:
        if settings.qdrant_url:
            logger.info("Connecting to remote Qdrant server at %s", settings.qdrant_url)
            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key,
            )
        else:
            logger.info("Using local file-based Qdrant at %s", settings.qdrant_local_path)
            self.client = QdrantClient(path=settings.qdrant_local_path)

        self.collection_name = settings.collection_name
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection_name):
            return

        logger.info("Creating Qdrant collection '%s'...", self.collection_name)
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=1024,  # BGE-M3 dense vector dimension
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams()
            },
        )

        # Create payload indexes on remote Qdrant servers for fast pre-filtering
        if settings.qdrant_url:
            for field_name, schema in [
                ("allowed_roles", models.PayloadSchemaType.KEYWORD),
                ("doc_id", models.PayloadSchemaType.KEYWORD),
                ("version", models.PayloadSchemaType.INTEGER),
            ]:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=schema,
                )

    def get_document_state(self, doc_id: str) -> tuple[str | None, int]:
        """Returns (file_hash, max_version) for an already-indexed document."""
        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchValue(value=doc_id),
                    )
                ]
            ),
            limit=100,
            with_payload=["file_hash", "version"],
            with_vectors=False,
        )
        if not points:
            return None, 0

        latest = max(points, key=lambda p: int((p.payload or {}).get("version", 0)))
        payload = latest.payload or {}
        return payload.get("file_hash"), int(payload.get("version", 0))

    def upsert_document_version(
        self,
        doc_id: str,
        file_name: str,
        file_hash: str,
        version: int,
        allowed_roles: list[str],
        chunks: list[TextChunk],
        embeddings: list[HybridEmbedding],
    ) -> int:
        """
        Zero-downtime update: inserts all chunks for the new version first,
        then deletes chunks belonging to older versions only after upsert succeeds.
        """
        if not allowed_roles:
            raise ValueError("allowed_roles cannot be empty (Deny-by-Default policy).")

        points: list[models.PointStruct] = []
        for chunk, emb in zip(chunks, embeddings):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_id}:v{version}:{chunk.chunk_index}"))
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        "dense": emb.dense,
                        "sparse": models.SparseVector(
                            indices=emb.sparse_indices,
                            values=emb.sparse_values,
                        ),
                    },
                    payload={
                        "doc_id": doc_id,
                        "file_name": file_name,
                        "file_hash": file_hash,
                        "version": version,
                        "allowed_roles": list(set(allowed_roles)),
                        "page_number": chunk.page_number,
                        "section_title": chunk.section_title,
                        "chunk_index": chunk.chunk_index,
                        "display_text": chunk.display_text,
                    },
                )
            )

        # Upsert in batches to avoid oversized payloads
        batch_size = 64
        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i : i + batch_size],
                wait=True,
            )

        # Delete older versions only after the new version is safely stored
        if version > 1:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="doc_id",
                                match=models.MatchValue(value=doc_id),
                            ),
                            models.FieldCondition(
                                key="version",
                                range=models.Range(lt=version),
                            ),
                        ]
                    )
                ),
                wait=True,
            )

        return len(points)

    def sync_document_roles(self, doc_id: str, allowed_roles: list[str]) -> None:
        """
        Updates access roles on existing chunks without re-embedding the document.
        Called by the .NET Core Backend Outbox worker on permission changes.
        """
        if not allowed_roles:
            raise ValueError("allowed_roles cannot be empty.")

        self.client.set_payload(
            collection_name=self.collection_name,
            payload={"allowed_roles": list(set(allowed_roles))},
            points=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchValue(value=doc_id),
                    )
                ]
            ),
            wait=True,
        )

    def hybrid_search(
        self,
        query_embedding: HybridEmbedding,
        user_roles: list[str],
        limit: int = settings.prefetch_limit,
    ) -> list[RetrievedChunk]:
        """
        Executes Dense + Sparse hybrid search (RRF fusion) with mandatory
        server-side RBAC pre-filtering.
        """
        # Deny-by-default: never execute an unfiltered query
        if not user_roles:
            return []

        rbac_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="allowed_roles",
                    match=models.MatchAny(any=user_roles),
                )
            ]
        )

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=query_embedding.dense,
                    using="dense",
                    filter=rbac_filter,
                    limit=limit,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=query_embedding.sparse_indices,
                        values=query_embedding.sparse_values,
                    ),
                    using="sparse",
                    filter=rbac_filter,
                    limit=limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )

        results: list[RetrievedChunk] = []
        for point in response.points:
            p = point.payload or {}
            results.append(
                RetrievedChunk(
                    doc_id=p.get("doc_id", ""),
                    file_name=p.get("file_name", ""),
                    version=int(p.get("version", 1)),
                    page_number=int(p.get("page_number", 1)),
                    section_title=p.get("section_title", ""),
                    chunk_index=int(p.get("chunk_index", 0)),
                    allowed_roles=p.get("allowed_roles", []),
                    display_text=p.get("display_text", ""),
                    retrieval_score=float(point.score or 0.0),
                )
            )
        return results