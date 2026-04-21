from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import Reranker
from src.retrieval.second_reranker import SecondReranker

class ContextCompressor:
    def __init__(self, model_name="google/flan-t5-base"):
        print("Loading compression model...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def compress(self, query, results, max_chunks=5):
        """
        results = top 5 from second reranker
        """

        context = ""

        for r in results[:max_chunks]:
            context += r["chunk"] + "\n\n"

        prompt = f"""
        Given the question and context, extract the most relevant information only.

        Question:
        {query}

        Context:
        {context}

        Provide a concise and relevant summary.
        """

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=0.3
        )

        compressed = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return compressed


# -------------------------
# TEST
# -------------------------

if __name__ == "__main__":
    retriever = HybridRetriever()
    reranker = Reranker()
    second_reranker = SecondReranker()
    compressor = ContextCompressor()

    query = "What is machine learning?"

    results = retriever.retrieve(query, top_k=50)
    top_20 = reranker.rerank(query, results, top_k=20)
    top_5 = second_reranker.rerank(query, top_20, top_k=5)

    compressed_context = compressor.compress(query, top_5)

    print("\nCOMPRESSED CONTEXT:\n")
    print(compressed_context)