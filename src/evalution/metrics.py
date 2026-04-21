import json
import random
import numpy as np
from tqdm import tqdm

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from src.retrieval.hybrid_retriever import HybridRetriever


# -------------------------
# LOAD DATA
# -------------------------

DATA_PATH = "data/processed/chunks.json"


def load_chunks():
    with open(DATA_PATH, "r") as f:
        chunks = json.load(f)
    return chunks


# -------------------------
# SYNTHETIC QUERY GENERATION
# -------------------------

class QueryGenerator:
    def __init__(self, model_name="google/flan-t5-base"):
        print("Loading query generation model...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def generate(self, chunk):
        prompt = f"""
        Generate a question that can be answered from the following text:

        Text:
        {chunk}

        Question:
        """

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=50,
            temperature=0.7
        )

        question = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return question


# -------------------------
# METRICS
# -------------------------

def recall_at_k(retrieved_indices, ground_truth_idx, k):
    return int(ground_truth_idx in retrieved_indices[:k])


def mean_reciprocal_rank(retrieved_indices, ground_truth_idx):
    for rank, idx in enumerate(retrieved_indices):
        if idx == ground_truth_idx:
            return 1 / (rank + 1)
    return 0


# -------------------------
# EVALUATION PIPELINE
# -------------------------

def evaluate(num_samples=50, k=10):
    chunks = load_chunks()
    retriever = HybridRetriever()
    generator = QueryGenerator()

    recall_scores = []
    mrr_scores = []

    print("\nGenerating queries and evaluating...\n")

    for _ in tqdm(range(num_samples)):

        # Pick random chunk
        gt_idx = random.randint(0, len(chunks) - 1)
        chunk = chunks[gt_idx]

        # Generate query
        query = generator.generate(chunk)

        # Retrieve
        results = retriever.retrieve(query, top_k=50)

        # Get retrieved indices
        retrieved_indices = [
            retriever.chunks.index(r["chunk"]) for r in results
        ]

        # Compute metrics
        recall_scores.append(recall_at_k(retrieved_indices, gt_idx, k))
        mrr_scores.append(mean_reciprocal_rank(retrieved_indices, gt_idx))

    print("\n📊 Evaluation Results:")
    print(f"Recall@{k}: {np.mean(recall_scores):.4f}")
    print(f"MRR: {np.mean(mrr_scores):.4f}")


# -------------------------
# RUN
# -------------------------

if __name__ == "__main__":
    evaluate(num_samples=30, k=10)