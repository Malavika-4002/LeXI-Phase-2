# src/summarizer/clean_abstractive_dataset.py

import json
import re
from pathlib import Path
from tqdm import tqdm


# Correct paths based on your project structure
INPUT_PATH = Path("data/processed/abstractive_dataset.jsonl")
OUTPUT_PATH = Path("data/processed/abstractive_dataset_clean.jsonl")


def clean_text(text: str) -> str:
    # Remove OCR artifacts like o+
    text = re.sub(r"\bo\+\b", "", text)

    # Fix broken words: capi tal -> capital
    text = re.sub(r"(\w)\s+(\w)", r"\1\2", text)

    # Normalize sentence tags
    text = re.sub(r"<s>\s*", "<s> ", text)
    text = re.sub(r"\s*</s>", " </s>", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def clean_summary(summary: str) -> str:
    # Remove page numbers (e.g., 554, 559, 333)
    summary = re.sub(r"\b\d{2,4}\b", "", summary)

    # Normalize whitespace
    summary = re.sub(r"\s+", " ", summary)

    return summary.strip()


def main():
    cleaned_count = 0

    with open(INPUT_PATH, "r", encoding="utf-8") as fin, \
         open(OUTPUT_PATH, "w", encoding="utf-8") as fout:

        for line in tqdm(fin, desc="Cleaning abstractive dataset"):
            data = json.loads(line)

            input_text = clean_text(data["input"])
            target_text = clean_summary(data["target"])

            # Drop weak samples
            if len(input_text.split()) < 50 or len(target_text.split()) < 10:
                continue

            fout.write(json.dumps({
                "input": input_text,
                "target": target_text
            }, ensure_ascii=False) + "\n")

            cleaned_count += 1

    print(f"Cleaned samples written: {cleaned_count}")


if __name__ == "__main__":
    main()
