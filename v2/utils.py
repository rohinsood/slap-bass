"""
Utility functions for bass technique sheet music generation.
"""

def map_technique_label(model_label: str) -> str:
    """
    Map model output labels to PRD-required labels.
    
    Args:
        model_label: Model output label (ST, SP, or MU)
        
    Returns:
        Mapped label (S, P, or M)
    """
    label_mapping = {
        'ST': 'S',  # Slap Thumb -> Slap
        'SP': 'P',  # Slap Pop -> Pop
        'MU': 'M'   # Muted -> Muted
    }
    return label_mapping.get(model_label, 'M')  # Default to M if unknown


def pitch_to_midi_note(pitch_hz: float) -> int:
    """
    Convert pitch in Hz to MIDI note number.
    
    Args:
        pitch_hz: Pitch frequency in Hz
        
    Returns:
        MIDI note number (0-127), or None if invalid
    """
    if pitch_hz <= 0:
        return None
    
    # MIDI note formula: n = 69 + 12 * log2(f / 440)
    import math
    midi_note = 69 + 12 * math.log2(pitch_hz / 440.0)
    midi_note = round(midi_note)
    
    # Clamp to valid MIDI range
    if midi_note < 0:
        return 0
    if midi_note > 127:
        return 127
    
    return midi_note


def midi_to_note_name(midi_note: int) -> tuple:
    """
    Convert MIDI note number to note name and octave.
    
    Args:
        midi_note: MIDI note number (0-127)
        
    Returns:
        Tuple of (note_name, octave) where note_name is like 'C', 'C#', 'D', etc.
    """
    note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    octave = (midi_note // 12) - 1
    note_name = note_names[midi_note % 12]
    return (note_name, octave)


def snap_midi_to_key(midi_note: int, key_root: str = 'G', mode: str = 'minor') -> int:
    """
    Snap a MIDI note to the nearest pitch in the given key.

    Currently supports simple diatonic keys; for this project we mainly
    care about G minor.
    """
    # Map note names to semitones
    note_to_semitone = {
        'C': 0, 'C#': 1, 'Db': 1,
        'D': 2, 'D#': 3, 'Eb': 3,
        'E': 4, 'F': 5, 'F#': 6, 'Gb': 6,
        'G': 7, 'G#': 8, 'Ab': 8,
        'A': 9, 'A#': 10, 'Bb': 10,
        'B': 11,
    }

    # Define scale degrees (semitones from root) for natural minor
    if mode.lower().startswith('min'):
        scale_degrees = [0, 2, 3, 5, 7, 8, 10]
    else:
        # default to major
        scale_degrees = [0, 2, 4, 5, 7, 9, 11]

    root_semitone = note_to_semitone.get(key_root.capitalize(), 7)  # default G

    # Allowed pitch classes in key
    allowed_pcs = [((root_semitone + d) % 12) for d in scale_degrees]

    pc = midi_note % 12
    if pc in allowed_pcs:
        return midi_note

    # Find nearest allowed pitch class (minimize semitone distance)
    best_pc = None
    best_dist = 128
    for candidate in allowed_pcs:
        # distance around the circle of 12
        dist = min((pc - candidate) % 12, (candidate - pc) % 12)
        if dist < best_dist:
            best_dist = dist
            best_pc = candidate

    if best_pc is None:
        return midi_note

    # Adjust midi_note to nearest octave of best_pc
    base = midi_note - pc  # strip current pc
    candidates = [base + best_pc - 12, base + best_pc, base + best_pc + 12]
    best = min(candidates, key=lambda n: abs(n - midi_note))
    return best
