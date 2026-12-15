import logging
from dataclasses import dataclass

from FlagEmbedding import BGEM3FlagModel, FlagReranker

from app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class HybridEmbedding:
    dense: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]


class PersianEmbeddingService:
    """
    Wraps BGE-M3 (producing both dense semantic and sparse lexical vectors)
    and BGE-Reranker-v2-M3 for high-precision Persian retrieval.
    """

    def __init__(self) -> None:
        self._embedder: BGEM3FlagModel | None = None
        self._reranker: FlagReranker | None = None

    @property
    def embedder(self) -> BGEM3FlagModel:
        if self._embedder is None:
            logger.info("Loading embedding model %s (fp16=%s)...", settings.embedding_model, settings.use_fp16)
            self._embedder = BGEM3FlagModel(
                settings.embedding_model,
                use_fp16=settings.use_fp16,
            )
        return self._embedder

    @property
    def reranker(self) -> FlagReranker:
        if self._reranker is None:
            logger.info("Loading reranker model %s (fp16=%s)...", settings.reranker_model, settings.use_fp16)
            self._reranker = FlagReranker(
                settings.reranker_model,
                use_fp16=settings.use_fp16,
            )
        return self._reranker

    def encode(self, texts: list[str], batch_size: int = 12) -> list[HybridEmbedding]:
        if not texts:
            return []

        output = self.embedder.encode(
            texts,
            batch_size=batch_size,
            max_length=1024,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )

        dense_vecs = output["dense_vecs"]
        lexical_weights = output["lexical_weights"]

        embeddings: list[HybridEmbedding] = []
        for dense, sparse_dict in zip(dense_vecs, lexical_weights):
            indices: list[int] = []
            values: list[float] = []
            for token_id, weight in sparse_dict.items():
                w = float(weight)
                if w > 0.0:
                    indices.append(int(token_id))
                    values.append(w)

            embeddings.append(
                HybridEmbedding(
                    dense=[float(x) for x in dense],
                    sparse_indices=indices,
                    sparse_values=values,
                )
            )
        return embeddings

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []

        pairs = [[query, passage] for passage in passages]
        scores = self.reranker.compute_score(pairs, normalize=True)

        # FlagReranker returns a scalar float when given a single pair
        if isinstance(scores, (int, float)):
            return [float(scores)]
        return [float(s) for s in scores]