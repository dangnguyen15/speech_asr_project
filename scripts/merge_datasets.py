import os
import shutil

BASE_DIR = "data/processed"
OUT_DIR = os.path.join(BASE_DIR, "combined")

AUDIO_OUT = os.path.join(OUT_DIR, "audio")
TRANSCRIPT_OUT = os.path.join(OUT_DIR, "transcripts.txt")

os.makedirs(AUDIO_OUT, exist_ok=True)

DATASETS = ["vivos", "fpt"]

def merge_dataset(name):
    src_audio = os.path.join(BASE_DIR, name, "audio")
    src_txt = os.path.join(BASE_DIR, name, "transcripts.txt")

    if not os.path.exists(src_audio) or not os.path.exists(src_txt):
        print(f"⚠️ Skip {name} (missing files)")
        return []

    lines = []

    with open(src_txt, encoding="utf-8") as f:
        for line in f:
            wav, text = line.strip().split("|", 1)

            src_wav = os.path.join(src_audio, wav)
            new_wav = f"{name}_{wav}"
            dst_wav = os.path.join(AUDIO_OUT, new_wav)

            if not os.path.exists(dst_wav):
                shutil.copy2(src_wav, dst_wav)

            lines.append(f"{new_wav}|{text}")

    return lines


def main():
    all_lines = []

    for ds in DATASETS:
        print(f"🔄 Merging {ds}...")
        all_lines.extend(merge_dataset(ds))

    with open(TRANSCRIPT_OUT, "w", encoding="utf-8") as f:
        for line in all_lines:
            f.write(line + "\n")

    print("✅ Merge completed")
    print(f"🎧 Total samples: {len(all_lines)}")
    print(f"📁 Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
