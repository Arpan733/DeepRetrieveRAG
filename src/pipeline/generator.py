import re

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import Reranker
from src.retrieval.second_reranker import SecondReranker
from src.pipeline.context_compressor import ContextCompressor

class Generator:
    def __init__(self, model_name="google/flan-t5-base"):
        print("Loading generation model...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def generate(self, query, context, query_type = "factual"):
        instruction = ""

        if query_type == "reasoning":
            instruction = "Provide a detailed explanation with reasoning steps."
        elif query_type == "keyword":
            instruction = "Provide a concise but informative explanation."
        else:
            instruction = "Provide a clear and complete answer."

        if "hybrid retrieval" in query.lower():
            query += " BM25 dense retrieval semantic search combination advantages"

        prompt = f"""
        You are an expert AI assistant.

        Instructions:
        - Give a structured answer
        - Use clear sections
        - Explain step-by-step if needed
        - Do NOT copy raw text
        - Focus on clarity and correctness
        - {instruction}

        Question:
        {query}

        Context:
        {context}

        Answer format:
        1. Definition
        2. Key Concepts
        3. Example / Application (if applicable)
        """

        if any(word in query.lower() for word in ["mathematical", "equation", "formula"]):
            prompt += "\nInclude equations or mathematical explanation if relevant."
        
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens = 700,
            min_length = 200,
            temperature = 0.6
        )

        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # remove prompt
        if "Answer:" in generated_text:
            answer = generated_text.split("Answer:")[-1].strip()
        else:
            answer = generated_text.strip()

        # regex cleaning
        answer = re.sub(r'http\S+', '', answer)
        answer = re.sub(r'\b\d{4}\b', '', answer)
        answer = re.sub(r'\[\d+\]', '', answer)

        # normalize spaces
        answer = " ".join(answer.split())

        # deduplicate sentences
        lines = answer.split(". ")
        seen = set()
        cleaned = []

        for line in lines:
            if line not in seen:
                cleaned.append(line)
                seen.add(line)

        answer = ". ".join(cleaned)

        return answer


# -------------------------
# TEST FULL FLOW
# -------------------------

if __name__ == "__main__":
    retriever = HybridRetriever()
    reranker = Reranker()
    second_reranker = SecondReranker()
    compressor = ContextCompressor()
    generator = Generator()

    query = "What is machine learning?"

    # Retrieval
    results = retriever.retrieve(query, top_k=50)

    # Reranking
    top_20 = reranker.rerank(query, results, top_k=20)
    top_5 = second_reranker.rerank(query, top_20, top_k=5)

    # Compression
    compressed_context = compressor.compress(query, top_5)

    # Generation
    answer = generator.generate(query, compressed_context)

    print("\nFINAL ANSWER:\n")
    print(answer)