import sounddevice as sd
from scipy.io.wavfile import write
import whisper
import numpy as np

fs = 44100  # Sample rate
seconds = 10  # Duration

print("Recording...")
recording = sd.rec(int(seconds * fs), samplerate=fs, channels=2)
sd.wait()
write("output.wav", fs, (recording * 32767).astype(np.int16))
print("Saved to output.wav")


# Load the base model (you can use "tiny", "base", "small", "medium", or "large")
model = whisper.load_model("base")

# Transcribe an audio file (MP3, WAV, M4A, etc.)
result = model.transcribe("output.wav")

# Save the transcript into a text file and export it.
with open("transcript.txt","w") as file:
    file.write(result["text"])

# Print the recognized text
print(result["text"])