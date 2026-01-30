"""
Model inference for technique classification.
"""

import numpy as np
import joblib
import librosa
import os


SAMPLE_RATE = 44100


def load_model(model_path: str = None):
    """
    Load the trained Random Forest classifier model.
    
    Args:
        model_path: Path to model file. If None, looks in parent directory.
        
    Returns:
        Loaded model object
    """
    if model_path is None:
        # Look for model in parent directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(script_dir)
        model_path = os.path.join(parent_dir, 'random_forest_slap_classifier.pkl')
    
    model = joblib.load(model_path)
    return model


def extract_features(audio_segment: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Extract MFCC features from audio segment matching training pipeline.
    
    Args:
        audio_segment: Audio segment array
        sr: Sample rate
        
    Returns:
        Feature array of shape (1, 13) - 13 MFCC coefficients averaged over time
    """
    # Extract 13 MFCC coefficients
    mfcc = librosa.feature.mfcc(y=audio_segment, sr=sr, n_mfcc=13)
    
    # Take mean over time axis (axis=1) to get single feature vector
    mfcc_mean = np.mean(mfcc, axis=1)
    
    # Reshape to (1, 13) for model prediction
    features = mfcc_mean.reshape(1, -1)
    
    return features


def predict_technique(model, audio_segment: np.ndarray, sr: int = SAMPLE_RATE) -> str:
    """
    Predict technique label for an audio segment.
    
    Args:
        model: Loaded model object
        audio_segment: Audio segment array
        sr: Sample rate
        
    Returns:
        Technique label (ST, SP, or MU)
    """
    # Skip very short segments
    if len(audio_segment) < 512:
        return 'MU'  # Default to muted for very short segments
    
    try:
        features = extract_features(audio_segment, sr)
        prediction = model.predict(features)[0]
        return prediction
    except Exception as e:
        print(f"Warning: Prediction failed: {e}")
        return 'MU'  # Default to muted on error
