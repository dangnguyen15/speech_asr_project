import json
import os

TRANSCRIPT = "data/processed/combined/transcripts.txt"
OUT_DIR = "training/tokenizer"

os.makedirs(OUT_DIR, exist_ok=True)

vocab = set()

with open(TRANSCRIPT, encoding="utf-8") as f:
    for line in f:
        _, text = line.strip().split("|", 1)
        vocab.update(list(text))

vocab = sorted(vocab)

# Special tokens
vocab_dict = {c: i for i, c in enumerate(vocab)}
vocab_dict["|"] = len(vocab_dict)  # word delimiter
vocab_dict["[UNK]"] = len(vocab_dict)
vocab_dict["[PAD]"] = len(vocab_dict)

with open(os.path.join(OUT_DIR, "vocab.json"), "w", encoding="utf-8") as f:
    json.dump(vocab_dict, f, ensure_ascii=False, indent=2)

print(f"✅ Tokenizer built, vocab size: {len(vocab_dict)}")
