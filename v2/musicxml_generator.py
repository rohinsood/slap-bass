"""
MusicXML generation with technique annotations.
"""

from music21 import stream, note, meter, tempo, clef, expressions, key
import numpy as np


def create_score(bpm: float = 120.0, key_signature: str | None = None):
    """
    Create a new MusicXML score structure.
    
    Args:
        bpm: Beats per minute for tempo
        
    Returns:
        Tuple of (music21 Score object, bpm)
    """
    score = stream.Score()
    part = stream.Part()
    
    # Add bass clef
    part.append(clef.BassClef())
    
    # Add time signature (4/4 default, can be adjusted)
    part.append(meter.TimeSignature('4/4'))
    
    # Add key signature if provided
    if key_signature:
        # Very simple parser for things like "G minor", "Gm", "G maj"
        ks = key_signature.strip().lower()
        if 'minor' in ks or ks.endswith('m'):
            mode = 'minor'
        else:
            mode = 'major'
        root = ks[0].upper()
        part.append(key.Key(root, mode))

    # Add tempo
    part.append(tempo.MetronomeMark(number=bpm))
    
    score.append(part)
    return score, bpm


def add_note_with_annotation(part: stream.Part, note_name: str, octave: int,
                            start_time: float, duration: float, 
                            technique_label: str, bpm: float = 120.0):
    """
    Add a note to the part with technique annotation above it.
    
    Args:
        part: music21 Part object
        note_name: Note name (e.g., 'C', 'C#', 'D')
        octave: Octave number
        start_time: Start time in seconds
        duration: Duration in seconds
        technique_label: Technique label ('S', 'P', or 'M')
        bpm: Beats per minute for timing conversion
    """
    # Create note
    n = note.Note(f"{note_name}{octave}")

    # Convert duration from seconds to quarter notes.
    # At 120 BPM: 1 quarter note = 0.5 seconds.
    seconds_per_quarter = 60.0 / bpm
    quarter_duration = duration / seconds_per_quarter

    # Round to nearest 16th note (0.25) and clamp to a reasonable range
    quarter_duration = round(quarter_duration * 4) / 4
    if quarter_duration <= 0:
        quarter_duration = 0.25
    if quarter_duration > 4.0:
        quarter_duration = 4.0

    n.duration.quarterLength = quarter_duration
    
    # Add technique annotation:
    # - As a TextExpression (above staff)
    # - Also as a lyric to maximize visibility in notation software
    if technique_label:
        text_exp = expressions.TextExpression(technique_label)
        n.expressions.append(text_exp)
        n.addLyric(technique_label)
    
    # IMPORTANT: To avoid inexpressible durations and complex rests,
    # we append notes sequentially instead of relying on absolute
    # start times. This preserves note order and technique labels
    # while keeping MusicXML export simple and robust.
    part.append(n)


def generate_musicxml(notes_data: list, output_path: str, bpm: float = 120.0, key_signature: str | None = None):
    """
    Generate MusicXML file from detected notes and techniques.
    
    Args:
        notes_data: List of dicts with keys: 'start_time', 'duration', 'pitch_hz', 'technique'
        output_path: Path to save MusicXML file
        bpm: Beats per minute for tempo (default 120)
        key_signature: e.g. "G minor"
    """
    score, bpm = create_score(bpm, key_signature)
    part = score.parts[0]
    
    # Import utility for pitch conversion
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from utils import pitch_to_midi_note, midi_to_note_name, snap_midi_to_key
    
    notes_added = 0
    for note_data in notes_data:
        pitch_hz = note_data.get('pitch_hz')
        technique = note_data.get('technique', 'M')
        start_time = note_data.get('start_time', 0.0)
        duration = note_data.get('duration', 0.5)
        
        # Convert pitch to note name; if pitch missing, still create a default note
        midi_note = None
        if pitch_hz:
            midi_note = pitch_to_midi_note(pitch_hz)

        if midi_note is not None:
            # Snap to key if provided (e.g., G minor)
            if key_signature:
                ks = key_signature.strip().lower()
                if 'minor' in ks or ks.endswith('m'):
                    mode = 'minor'
                else:
                    mode = 'major'
                root = ks[0].upper()
                midi_note = snap_midi_to_key(midi_note, key_root=root, mode=mode)

            note_name, octave = midi_to_note_name(midi_note)
        else:
            # Fallback: use a default pitch in bass range (e.g., G2)
            note_name, octave = 'G', 2

        add_note_with_annotation(part, note_name, octave, start_time, duration, technique, bpm)
        notes_added += 1
    
    # Write MusicXML file
    score.write('musicxml', fp=output_path)
    print(f"MusicXML file saved to: {output_path} ({notes_added} notes)")
