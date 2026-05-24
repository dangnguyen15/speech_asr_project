import os
import librosa
import soundfile as sf

RAW = "data/raw/fpt"
OUT = "data/processed/fpt"

os.makedirs(os.path.join(OUT, "audio"), exist_ok=True)

input_txt = os.path.join(RAW, "transcriptALL.txt")
output_txt = os.path.join(OUT, "transcripts.txt")

with open(input_txt, encoding="utf-8") as f, \
     open(output_txt, "w", encoding="utf-8") as out:

    for line in f:
        line = line.strip()
        if not line:
            continue

        # Tách filename và text
        if "|" in line:
            filename, text = line.split("|", 1)
        else:
            filename, text = line.split(" ", 1)

        filename = filename.strip()
        text = text.strip().lower()

        mp3_path = os.path.join(RAW, "mp3", filename)
        if not os.path.exists(mp3_path):
            print(f"[WARN] Missing file: {mp3_path}")
            continue

        wav_name = filename.replace(".mp3", ".wav")
        wav_path = os.path.join(OUT, "audio", wav_name)

        audio, _ = librosa.load(mp3_path, sr=16000, mono=True)
        sf.write(wav_path, audio, 16000)

        out.write(f"{wav_name}|{text}\n")

print("✅ FPT processed successfully")
