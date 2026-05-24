import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def prepare_dataset(batch, processor):
    audio_path = os.path.join(BASE_DIR, "..", batch["audio"])  # ".." vì script trong training/
    audio_path = os.path.normpath(audio_path)
    
    import torchaudio
    audio, sr = torchaudio.load(audio_path)
    
    if sr != SAMPLE_RATE:
        audio = torchaudio.functional.resample(audio, sr, SAMPLE_RATE)

    batch["input_values"] = processor(
        audio.squeeze().numpy(),
        sampling_rate=SAMPLE_RATE
    ).input_values[0]

    with processor.as_target_processor():
        batch["labels"] = processor(batch["text"]).input_ids

    return batch
