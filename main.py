import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
from faster_whisper import WhisperModel

# -----------------------
# Settings
# -----------------------
SAMPLE_RATE = 16000
DURATION = 1  # seconds

print("Loading Whisper model...")

model = WhisperModel(
    "large-v3",
    device="cuda",
    compute_type="float16"
)

print("Model loaded.\n")

# -----------------------
# Record audio
# -----------------------

print("🎤 Speak now...")

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype=np.float32
)

sd.wait()

print("Recording finished.\n")

# Save for debugging (optional)
write("recorded.wav", SAMPLE_RATE, (audio * 32767).astype(np.int16))

# -----------------------
# Transcribe
# -----------------------

segments, info = model.transcribe(
    "sample.wav",
    beam_size=1,
    vad_filter=True
)

print(f"Detected language: {info.language}")
print("-" * 50)

for segment in segments:
    print(segment.text)