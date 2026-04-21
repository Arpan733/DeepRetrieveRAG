import json
import random

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


DATA_PATH = "data/processed/chunks.json"
OUTPUT_PATH = "data/processed/train_data.json"


def load_chunks():
    with open(DATA_PATH, "r") as f:
        return json.load(f)


class QueryGenerator:
    def __init__(self, model_name="google/flan-t5-base"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def generate(self, chunk):
        prompt = f"""
        Generate a question answerable from the text:

        {chunk}

        Question:
        """

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=50,
            temperature=0.7
        )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)


def create_dataset(num_samples=100):
    chunks = load_chunks()
    generator = QueryGenerator()

    dataset = []

    for _ in range(num_samples):
        pos_idx = random.randint(0, len(chunks) - 1)
        neg_idx = random.randint(0, len(chunks) - 1)

        query = generator.generate(chunks[pos_idx])

        dataset.append({
            "query": query,
            "positive": chunks[pos_idx],
            "negative": chunks[neg_idx]
        })

    with open(OUTPUT_PATH, "w") as f:
        json.dump(dataset, f, indent=2)

    print("✅ Training data generated!")


if __name__ == "__main__":
    create_dataset(num_samples=100)