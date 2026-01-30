import sounddevice as sd
import numpy as np
import joblib
import librosa

# Load model
model = joblib.load("random_forest_slap_classifier.pkl")

SAMPLE_RATE = 44100
FRAME_SIZE = 2205  # Updated from 2048
HOP_LENGTH = 512   # Can be kept the same or adjusted if needed

def extract_features(audio):
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=13)
    return np.mean(mfcc.T, axis=0).reshape(1, -1)

def callback(indata, frames, time, status):
    audio = indata[:, 0]

    # Use librosa's YIN pitch detection to estimate pitch presence
    try:
        pitch = librosa.yin(audio, fmin=41, fmax=500, sr=SAMPLE_RATE, frame_length=FRAME_SIZE)
        pitch_confidence = np.mean(pitch[pitch > 0])  # basic heuristic
    except:
        pitch_confidence = 0

    # Use RMS energy to check if it's above a threshold (i.e. not silence)
    rms = np.sqrt(np.mean(audio**2))

    if rms > 0.01:  # tune this based on your interface
        try:
            features = extract_features(audio)
            prediction = model.predict(features)[0]
            print(f"🎸 Detected Slap Technique: {prediction}")
        except:
            pass  # skip errors quietly

# Set your input device (double check correct one!)
device_index = 1

print("🎧 Listening for slap bass... (Press Ctrl+C to stop)")
try:
    with sd.InputStream(device=device_index,
                        callback=callback,
                        channels=1,
                        samplerate=SAMPLE_RATE,
                        blocksize=FRAME_SIZE):
        while True:
            sd.sleep(1000)
except KeyboardInterrupt:
    print("👋 Stopped.")
