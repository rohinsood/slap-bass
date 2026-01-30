"""
Audio processing utilities for onset detection, segmentation, and pitch detection.
"""

import numpy as np
import librosa


SAMPLE_RATE = 44100


def load_audio(file_path: str, sr: int = SAMPLE_RATE) -> tuple:
    """
    Load MP3 audio file and convert to mono.
    
    Args:
        file_path: Path to MP3 file
        sr: Target sample rate (default 44100)
        
    Returns:
        Tuple of (audio_array, sample_rate)
    """
    audio, sr = librosa.load(file_path, sr=sr, mono=True)
    return audio, sr


def detect_onsets(audio: np.ndarray, sr: int = SAMPLE_RATE, 
                  hop_length: int = 512, backtrack: bool = True) -> np.ndarray:
    """
    Detect note onsets in audio using librosa.
    
    Args:
        audio: Audio signal array
        sr: Sample rate
        hop_length: Hop length for analysis
        backtrack: Whether to backtrack onsets to earlier local minima
        
    Returns:
        Array of onset times in seconds
    """
    onset_frames = librosa.onset.onset_detect(
        y=audio,
        sr=sr,
        hop_length=hop_length,
        backtrack=backtrack,
        units='time'
    )
    return onset_frames


def segment_audio(audio: np.ndarray, onsets: np.ndarray, 
                  sr: int = SAMPLE_RATE, min_duration: float = 0.01) -> list:
    """
    Segment audio into note-level segments based on detected onsets.
    
    Args:
        audio: Audio signal array
        onsets: Array of onset times in seconds
        sr: Sample rate
        min_duration: Minimum segment duration in seconds to keep
        
    Returns:
        List of tuples: [(start_time, end_time, audio_segment), ...]
    """
    segments = []
    
    for i in range(len(onsets)):
        start_time = onsets[i]
        
        # End time is next onset, or end of audio
        if i + 1 < len(onsets):
            end_time = onsets[i + 1]
        else:
            end_time = len(audio) / sr
        
        # Convert to samples
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        
        # Extract segment
        segment = audio[start_sample:end_sample]
        
        # Filter out very short segments (likely noise)
        duration = end_time - start_time
        if duration >= min_duration:
            segments.append((start_time, end_time, segment))
    
    return segments


def detect_pitch(audio_segment: np.ndarray, sr: int = SAMPLE_RATE, 
                 fmin: float = 43.0, fmax: float = 500.0) -> float:
    """
    Detect fundamental pitch of an audio segment using YIN algorithm.
    
    Args:
        audio_segment: Audio segment array
        sr: Sample rate
        fmin: Minimum frequency to search (Hz) - bass guitar low E is ~41 Hz
        fmax: Maximum frequency to search (Hz)
        
    Returns:
        Pitch frequency in Hz, or None if detection fails
    """
    frame_length = 4096
    if len(audio_segment) < frame_length:  # Need minimum samples for pitch detection
        return None
    
    try:
        pitch = librosa.yin(
            audio_segment,
            fmin=fmin,
            fmax=fmax,
            sr=sr,
            frame_length=frame_length
        )
        # Take median to get stable pitch estimate
        valid_pitches = pitch[pitch > 0]
        if len(valid_pitches) > 0:
            return float(np.median(valid_pitches))
        else:
            return None
    except Exception:
        return None
