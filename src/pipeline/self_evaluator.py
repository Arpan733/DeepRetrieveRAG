from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import Reranker
from src.retrieval.second_reranker import SecondReranker
from src.pipeline.context_compressor import ContextCompressor
from src.pipeline.generator import Generator


class SelfEvaluator:
    def __init__(self, model_name="google/flan-t5-base"):
        print("Loading evaluation model...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def evaluate(self, query, context, answer):
        prompt = f"""
        You are an AI evaluator.

        Evaluate the quality of the answer based on the question and context.

        Question:
        {query}

        Context:
        {context}

        Answer:
        {answer}

        Evaluate:
        1. Is the answer correct?
        2. Is it supported by the context?
        3. Is anything missing?

        Provide:
        - Confidence: High / Medium / Low
        - Short explanation
        """

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=0.3
        )

        evaluation = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return evaluation


# -------------------------
# TEST FULL SYSTEM
# -------------------------

if __name__ == "__main__":
    retriever = HybridRetriever()
    reranker = Reranker()
    second_reranker = SecondReranker()
    compressor = ContextCompressor()
    generator = Generator()
    evaluator = SelfEvaluator()

    query = "What is machine learning?"

    # Full pipeline
    results = retriever.retrieve(query, top_k=50)
    top_20 = reranker.rerank(query, results, top_k=20)
    top_5 = second_reranker.rerank(query, top_20, top_k=5)

    compressed_context = compressor.compress(query, top_5)
    answer = generator.generate(query, compressed_context)

    evaluation = evaluator.evaluate(query, compressed_context, answer)

    print("\nFINAL ANSWER:\n")
    print(answer)

    print("\nEVALUATION:\n")
    print(evaluation)