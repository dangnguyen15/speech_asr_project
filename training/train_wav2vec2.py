import os
import json
import torch
import torchaudio

from datasets import load_dataset
from transformers import (
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2CTCTokenizer,
    TrainingArguments,
    Trainer
)

# =========================
# CONFIG
# =========================
PRETRAINED_MODEL = "facebook/wav2vec2-large-xlsr-53"

TOKENIZER_DIR = "D:/speech_to_text/speech_asr_project/training/tokenizer"
MANIFEST_PATH = "D:/speech_to_text/speech_asr_project/data/processed/combined/manifest_fixed.jsonl"
OUTPUT_DIR = "D:/speech_to_text/speech_asr_project/checkpoints/wav2vec2-vi"

SAMPLE_RATE = 16000


def prepare_dataset(batch, processor):
    audio, sr = torchaudio.load(batch["audio"])

    if sr != SAMPLE_RATE:
        audio = torchaudio.functional.resample(audio, sr, SAMPLE_RATE)

    batch["input_values"] = processor(
        audio.squeeze().numpy(),
        sampling_rate=SAMPLE_RATE
    ).input_values[0]

    batch["labels"] = processor.tokenizer(batch["text"]).input_ids
    return batch

# =========================
# DATA COLLATOR
# =========================
def data_collator(features):
    input_values = [torch.tensor(f["input_values"], dtype=torch.float) for f in features]
    labels = [torch.tensor(f["labels"], dtype=torch.long) for f in features]

    batch = {
        "input_values": torch.nn.utils.rnn.pad_sequence(input_values, batch_first=True, padding_value=0.0),
        "labels": torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100),
    }
    return batch

# =========================
# MAIN
# =========================
def main():
    print("📦 Loading manifest...")
    dataset = load_dataset(
        "json",
        data_files={"train": MANIFEST_PATH},
        split="train"
    )

    print("🔤 Loading tokenizer...")
    tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(TOKENIZER_DIR)

    print("🎧 Loading feature extractor...")
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(PRETRAINED_MODEL)

    processor = Wav2Vec2Processor(
        feature_extractor=feature_extractor,
        tokenizer=tokenizer
    )

    print("🎧 Preparing dataset (Windows safe)...")
    dataset = dataset.map(
        lambda x: prepare_dataset(x, processor),
        remove_columns=dataset.column_names,
        num_proc=1
    )

    print("🧠 Loading model...")
    model = Wav2Vec2ForCTC.from_pretrained(
        PRETRAINED_MODEL,
        vocab_size=len(tokenizer),
        pad_token_id=tokenizer.pad_token_id,
        ctc_loss_reduction="mean"
    )
    model.freeze_feature_encoder()

    print("⚙️ Setting training arguments...")
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=20,
        gradient_accumulation_steps=2,
        num_train_epochs=5,
        learning_rate=1e-4,
        warmup_steps=500,
        logging_steps=100,
        save_steps=500,
        save_total_limit=2,
        fp16=False,
        do_eval=False,  # thay cho evaluation_strategy
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator
    )

    print("🚀 Start training...")
    trainer.train()

    print("💾 Saving model...")
    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    print("✅ Training completed!")

if __name__ == "__main__":
    main()
