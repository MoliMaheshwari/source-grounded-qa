from datasets import load_dataset

def load_wikipedia(split="train"):
    """
    Loads Wikipedia in streaming mode to avoid downloading full dataset.
    """
    dataset = load_dataset(
        "wikimedia/wikipedia",
        "20231101.en",
        split=split,
        streaming=True
    )
    return dataset
