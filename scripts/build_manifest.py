import os
import json

BASE_DIR = "data/processed/combined"
AUDIO_DIR = os.path.join(BASE_DIR, "audio")
TRANSCRIPT_PATH = os.path.join(BASE_DIR, "transcripts.txt")
OUTPUT_PATH = os.path.join(BASE_DIR, "manifest.jsonl")


def main():
    if not os.path.exists(TRANSCRIPT_PATH):
        raise FileNotFoundError(f"❌ Không tìm thấy {TRANSCRIPT_PATH}")

    if not os.path.exists(AUDIO_DIR):
        raise FileNotFoundError(f"❌ Không tìm thấy thư mục audio: {AUDIO_DIR}")

    count = 0

    with open(TRANSCRIPT_PATH, "r", encoding="utf-8") as fin, \
         open(OUTPUT_PATH, "w", encoding="utf-8") as fout:

        for line in fin:
            line = line.strip()
            if not line:
                continue

            # Format chuẩn: filename|text
            if "|" not in line:
                print(f"⚠️ Bỏ qua dòng lỗi format: {line}")
                continue

            filename, text = line.split("|", 1)
            audio_path = os.path.join(AUDIO_DIR, filename)

            if not os.path.exists(audio_path):
                print(f"⚠️ Không tìm thấy audio: {audio_path}")
                continue

            item = {
                "audio": audio_path.replace("\\", "/"),
                "text": text.strip()
            }

            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1

    print(f"✅ Đã tạo manifest.jsonl với {count} samples")
    print(f"📄 File: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
