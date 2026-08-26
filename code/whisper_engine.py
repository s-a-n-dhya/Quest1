"""Whisper model loading and audio transcription."""
import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from config import MODEL_ID, SAMPLE_RATE, CHANNELS, BYTES_PER_SAMPLE

print("Loading Whisper large-v3-turbo...")

device = "cuda:0" if torch.cuda.is_available() else "cpu"

if torch.cuda.is_available():
    dtype = torch.float16
    print("Using GPU:", torch.cuda.get_device_name(0))
else:
    dtype = torch.float32
    print("CUDA not available. Using CPU.")

model = AutoModelForSpeechSeq2Seq.from_pretrained(
    MODEL_ID,
    torch_dtype=dtype,
    low_cpu_mem_usage=True,
    use_safetensors=True,
)
model.to(device)

processor = AutoProcessor.from_pretrained(MODEL_ID)

whisper_pipe = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    torch_dtype=dtype,
    device=device,
)

print("Whisper loaded!")


def transcribe_audio(raw_audio, start_time, actual_duration=None):
    audio = np.frombuffer(raw_audio, dtype=np.int16).astype(np.float32)
    audio /= 32768.0

    if actual_duration is None:
        actual_duration = len(raw_audio) / (
            SAMPLE_RATE * CHANNELS * BYTES_PER_SAMPLE
        )

    end_time = start_time + actual_duration
    print(f"\nTranscribing {start_time:.1f}s → {end_time:.1f}s...")

    return whisper_pipe(
        audio,
        return_timestamps=True,
        generate_kwargs={"language": "en", "task": "transcribe"},
    )
