#src/abstractive_summarizer/split_abstractive_dataset.py

import json
import random
from pathlib import Path
from tqdm import tqdm

# ---------------- CONFIG ----------------
INPUT_FILE = Path("data/processed/abstractive_dataset_clean.jsonl")
OUTPUT_DIR = Path("data/processed")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42
# ----------------------------------------


def load_jsonl(path):
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))
    return samples


def write_jsonl(samples, path):
    with open(path, "w", encoding="utf-8") as f:
        for sample in tqdm(samples, desc=f"Writing {path.name}"):
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")


def main():
    assert INPUT_FILE.exists(), f"Missing input file: {INPUT_FILE}"

    print("Loading cleaned abstractive dataset...")
    data = load_jsonl(INPUT_FILE)

    total = len(data)
    print(f"Total samples: {total}")

    random.seed(RANDOM_SEED)
    random.shuffle(data)

    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]

    print(f"Train samples: {len(train_data)}")
    print(f"Validation samples: {len(val_data)}")
    print(f"Test samples: {len(test_data)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    write_jsonl(train_data, OUTPUT_DIR / "abstractive_train.jsonl")
    write_jsonl(val_data, OUTPUT_DIR / "abstractive_val.jsonl")
    write_jsonl(test_data, OUTPUT_DIR / "abstractive_test.jsonl")

    print("Dataset split completed successfully.")


if __name__ == "__main__":
    main()
