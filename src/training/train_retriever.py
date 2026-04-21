import json
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader


DATA_PATH = "data/processed/train_data.json"


def load_data():
    with open(DATA_PATH, "r") as f:
        return json.load(f)


def train():
    data = load_data()

    model = SentenceTransformer("all-MiniLM-L6-v2")

    train_examples = []

    for item in data:
        train_examples.append(
            InputExample(
                texts=[item["query"], item["positive"]],
                label=1.0
            )
        )

    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=8)

    loss = losses.CosineSimilarityLoss(model)

    model.fit(
        train_objectives=[(train_dataloader, loss)],
        epochs=1,
        warmup_steps=10
    )

    model.save("models/retriever")

    print("✅ Retriever trained and saved!")


if __name__ == "__main__":
    train()