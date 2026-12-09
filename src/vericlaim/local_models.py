"""Optional local neural retrieval and citation support."""

from functools import cached_property


class LocalPolicyModels:
    def __init__(self):
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.embedding_model = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cpu")
        self.reranking_model = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu")

    @cached_property
    def entailment_model(self):
        from sentence_transformers import CrossEncoder

        return CrossEncoder("facebook/bart-large-mnli", device="cpu")

    def embed(self, texts: list[str]):
        return self.embedding_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def rerank(self, query: str, clauses: list[str]):
        return self.reranking_model.predict([(query, clause) for clause in clauses], show_progress_bar=False)

    def supports(self, quote: str, assertion: str) -> bool:
        try:
            scorer = self.entailment_model
            entailment = next(index for index, label in scorer.config.id2label.items() if label.casefold() == "entailment")
            scores = scorer.predict([(quote, assertion)], apply_softmax=True, show_progress_bar=False)
        except (OSError, RuntimeError, ValueError, StopIteration):
            return False
        return bool(scores[0][entailment] >= 0.8)
