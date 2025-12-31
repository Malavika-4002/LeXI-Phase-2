import json
import os
import sentencepiece as spm
from tqdm import tqdm

# -----------------------------
# Paths (STRICTLY MATCH PROJECT)
# -----------------------------
TRAIN_FILE = "data/processed/abstractive_train.jsonl"
TOKENIZER_DIR = "tokenizer/sentencepiece"
CORPUS_FILE = os.path.join(TOKENIZER_DIR, "sp_corpus.txt")

VOCAB_SIZE = 8000
MODEL_PREFIX = os.path.join(TOKENIZER_DIR, "legal_bpe")

os.makedirs(TOKENIZER_DIR, exist_ok=True)


def build_corpus(jsonl_path, output_path):
    """
    Extracts source ('input') and target ('target') text into a single training corpus
    compatible with SentencePiece.
    """
    with open(jsonl_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:

        for line in tqdm(fin, desc="Building SentencePiece corpus"):
            sample = json.loads(line)
            # Use the correct keys in your JSONL
            if "input" in sample and "target" in sample:
                fout.write(sample["input"].strip() + "\n")
                fout.write(sample["target"].strip() + "\n")
            else:
                # In case a line is malformed
                print("Skipping malformed line:", line)


def train_sentencepiece():
    """
    Trains a SentencePiece BPE tokenizer on the prepared corpus
    """
    spm.SentencePieceTrainer.train(
        input=CORPUS_FILE,
        model_prefix=MODEL_PREFIX,
        vocab_size=VOCAB_SIZE,
        model_type="bpe",
        character_coverage=1.0,
        bos_id=1,
        eos_id=2,
        unk_id=0,
        pad_id=3,
        user_defined_symbols=["[SECTION]", "[CITATION]"]
    )


if __name__ == "__main__":
    print("Preparing corpus for SentencePiece...")
    build_corpus(TRAIN_FILE, CORPUS_FILE)

    print("Training SentencePiece tokenizer...")
    train_sentencepiece()

    print("SentencePiece tokenizer trained successfully.")
