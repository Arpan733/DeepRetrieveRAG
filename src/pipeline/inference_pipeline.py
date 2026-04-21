from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import Reranker
from src.retrieval.second_reranker import SecondReranker
from src.pipeline.context_compressor import ContextCompressor
from src.pipeline.generator import Generator
from src.pipeline.self_evaluator import SelfEvaluator
from src.query.query_classifier import QueryClassifier
from src.query.rewriter import QueryRewriter


class RAGPipeline:
    def __init__(self):
        print("Initializing RAG Pipeline...")

        self.retriever = HybridRetriever()
        self.reranker = Reranker()
        self.second_reranker = SecondReranker()
        self.compressor = ContextCompressor()
        self.generator = Generator()
        self.evaluator = SelfEvaluator()
        self.classifier = QueryClassifier()
        self.rewriter = QueryRewriter()

    def run(self, query):
        print("\n[0] Classifying query...")
        query_type = self.classifier.classify(query)
        print(f"Query Type: {query_type}")

        print("[0.5] Rewriting query...")
        rewritten_query = self.rewriter.rewrite(query)
        print(f"Rewritten Query: {rewritten_query}")

        alpha = 0.5

        if query_type == "keyword":
            alpha = 0.2
        elif query_type == "reasoning":
            alpha = 0.8

        print("\n[1] Retrieving...")
        results = self.retriever.retrieve(rewritten_query, top_k = 200, alpha = alpha)

        print("[2] First reranking...")
        top_20 = self.reranker.rerank(rewritten_query, results, top_k = 20)

        print("[3] Second reranking...")
        top_5 = self.second_reranker.rerank(rewritten_query, top_20, top_k = 10)
        filtered = [r for r in top_5 if r["second_rerank_score"] > 2.0]

        if len(filtered) < 2:
            filtered = top_5[:3]
            
        top_5 = filtered

        print("[4] Compressing context...")
        seen = set()
        clean_chunks = []

        for r in top_5:
            chunk = r["chunk"]

            # remove bad chunks
            if any(x in chunk.lower() for x in ["references", "bibliography", "isbn", "www.", "http", "doi", "springer", "vol.", "pp.", "et al"]):
                continue

            clean_chunks.append(chunk)

        context = "\n\n".join(clean_chunks)
        # compressed_context = self.compressor.compress(rewritten_query, top_5)

        print("[5] Generating answer...")
        # answer = self.generator.generate(query, compressed_context, query_type = query_type)
        answer = self.generator.generate(query, context, query_type = query_type)

        print("[6] Evaluating answer...")
        # evaluation = self.evaluator.evaluate(query, compressed_context, answer)
        evaluation = self.evaluator.evaluate(query, context, answer)

        return {
            "query": query,
            "query_type": query_type,
            "rewritten_query": rewritten_query,
            "answer": answer,
            "evaluation": evaluation,
            "sources": [r["metadata"] for r in top_5]
        }


# -------------------------
# TEST
# -------------------------

if __name__ == "__main__":
    pipeline = RAGPipeline()

    query = "What is machine learning?"

    result = pipeline.run(query)

    print("\nFINAL ANSWER:\n")
    print(result["answer"])

    print("\nEVALUATION:\n")
    print(result["evaluation"])

    print("\nSOURCES:\n")
    for s in result["sources"]:
        print(s)