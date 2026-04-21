class QueryClassifier:
    def __init__(self):
        print("Initializing query classifier...")

    def classify(self, query):
        query_lower = query.lower()

        # Simple rules (lightweight but effective)
        if any(word in query_lower for word in ["what", "who", "when", "where"]):
            return "factual"

        elif any(word in query_lower for word in ["why", "how"]):
            return "reasoning"

        else:
            return "keyword"