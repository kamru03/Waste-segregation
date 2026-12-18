"""CLI to generate the synthetic messy-waste conveyor dataset."""

from pathlib import Path
from waste_ai.config import DATA_DIR
from waste_ai.vision.dataset import generate_synthetic_dataset

if __name__ == "__main__":
    counts = generate_synthetic_dataset(Path(DATA_DIR))
    print("Generated dataset:", counts)
