import librosa
import soundfile as sf

audio, sr = librosa.load("story.mp3", sr=16000, mono=True)
sf.write("sample.wav", audio, sr)

print("Done! Saved as sample.wav")