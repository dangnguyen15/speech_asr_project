import json

# Đường dẫn cũ và đường dẫn mới
manifest_file = r"D:\speech_to_text\speech_asr_project\data\processed\combined\manifest.jsonl"
new_manifest_file = r"D:\speech_to_text\speech_asr_project\data\processed\combined\manifest_fixed.jsonl"

with open(manifest_file, "r", encoding="utf-8") as f_in, \
     open(new_manifest_file, "w", encoding="utf-8") as f_out:
    
    for line in f_in:
        data = json.loads(line)
        # Thêm prefix 'speech_to_text/' nếu chưa có
        if not data["audio"].startswith("speech_to_text/"):
            data["audio"] = "D:/speech_to_text/speech_asr_project/" + data["audio"]
        # Ghi dòng mới vào file
        f_out.write(json.dumps(data, ensure_ascii=False) + "\n")

print("✅ Đã tạo file manifest_fixed.jsonl với đường dẫn audio đã sửa.")
