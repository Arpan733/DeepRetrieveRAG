from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        print("Loading reranker model...")
        self.model = CrossEncoder(model_name)

    def rerank(self, query, results, top_k=20):
        """
        results = output from HybridRetriever
        """

        # Prepare (query, chunk) pairs
        pairs = [(query, r["chunk"]) for r in results]

        # Get scores
        scores = self.model.predict(pairs)

        # Attach scores
        for r, score in zip(results, scores):
            r["rerank_score"] = float(score)

        # Sort by rerank score
        reranked = sorted(results, key=lambda x: x["rerank_score"], reverse=True)

        return reranked[:top_k]


# -------------------------
# TEST
# -------------------------

if __name__ == "__main__":
    from hybrid_retriever import HybridRetriever

    retriever = HybridRetriever()
    reranker = Reranker()

    query = "What is machine learning?"

    # Step 1: Retrieve
    results = retriever.retrieve(query, top_k=50)

    # Step 2: Rerank
    reranked = reranker.rerank(query, results, top_k=5)

    for i, r in enumerate(reranked):
        print(f"\nResult {i+1}")
        print(r["chunk"][:200])
        print(f"Score: {r['rerank_score']}")