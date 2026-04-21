from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class QueryRewriter:
    def __init__(self, model_name="google/flan-t5-base"):
        print("Loading query rewriter...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def rewrite(self, query):
        prompt = f"""
        Rewrite the following query to improve retrieval for a search system.

        Query:
        {query}

        Improved Query:
        """

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=50,
            temperature=0.3
        )

        rewritten = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return rewritten