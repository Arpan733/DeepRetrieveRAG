from sentence_transformers import CrossEncoder


class SecondReranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        print("Loading second reranker model...")
        self.model = CrossEncoder(model_name)

    def rerank(self, query, results, top_k=5):
        """
        results = output from first reranker (Top 20)
        """

        pairs = [(query, r["chunk"]) for r in results]
        scores = self.model.predict(pairs)

        for r, score in zip(results, scores):
            r["second_rerank_score"] = float(score)

        reranked = sorted(results, key=lambda x: x["second_rerank_score"], reverse=True)

        return reranked[:top_k]


# -------------------------
# TEST FULL PIPELINE
# -------------------------

if __name__ == "__main__":
    from hybrid_retriever import HybridRetriever
    from reranker import Reranker

    retriever = HybridRetriever()
    reranker = Reranker()
    second_reranker = SecondReranker()

    query = "What is machine learning?"

    # Step 1: Hybrid Retrieval
    results = retriever.retrieve(query, top_k=50)

    # Step 2: First Reranker
    top_20 = reranker.rerank(query, results, top_k=20)

    # Step 3: Second Reranker
    top_5 = second_reranker.rerank(query, top_20, top_k=5)

    for i, r in enumerate(top_5):
        print(f"\nFinal Result {i+1}")
        print(r["chunk"][:200])
        print(f"Score: {r['second_rerank_score']}")