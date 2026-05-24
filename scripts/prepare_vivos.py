import os
import shutil

RAW = "data/raw/vivos"
OUT = "data/processed/vivos"

os.makedirs(os.path.join(OUT, "audio"), exist_ok=True)

def process_split(split, transcript_file):
    prompts_path = os.path.join(RAW, split, "prompts.txt")
    waves_root = os.path.join(RAW, split, "waves")

    with open(prompts_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            file_id, text = line.split(" ", 1)
            speaker = file_id[:10]   # VIVOSSPKxx hoặc VIVOSDEVxx

            src = os.path.join(waves_root, speaker, f"{file_id}.wav")
            dst = os.path.join(OUT, "audio", f"{file_id}.wav")

            if not os.path.exists(src):
                print(f"[WARN] Missing file: {src}")
                continue

            shutil.copy(src, dst)
            transcript_file.write(f"{file_id}.wav|{text.lower()}\n")

with open(os.path.join(OUT, "transcripts.txt"), "w", encoding="utf-8") as out_txt:
    process_split("train", out_txt)
    process_split("test", out_txt)

print("✅ VIVOS processed successfully")
