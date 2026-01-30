"""
Main application for bass technique sheet music generation.

Processes an MP3 file, detects notes, classifies techniques, and generates MusicXML.
"""

import os
import sys
import argparse
import random
from audio_processor import load_audio, detect_onsets, segment_audio, detect_pitch
from musicxml_generator import generate_musicxml


def process_audio_file(mp3_path: str, output_dir: str = None, bpm: float = 120.0, key_signature: str | None = None):
    """
    Process MP3 file and generate MusicXML with technique annotations.
    
    Args:
        mp3_path: Path to input MP3 file
        output_dir: Directory to save output (default: same as input file)
        bpm: Tempo in beats per minute
        key_signature: Optional key signature string, e.g. "G minor"
    """
    print(f"Loading audio file: {mp3_path}")
    
    # Load audio
    audio, sr = load_audio(mp3_path)
    print(f"Audio loaded: {len(audio)/sr:.2f} seconds, sample rate: {sr} Hz")
    
    # Detect onsets
    print("Detecting note onsets...")
    onsets = detect_onsets(audio, sr)
    print(f"Found {len(onsets)} onsets")
    
    # Segment audio
    print("Segmenting audio into notes...")
    segments = segment_audio(audio, onsets, sr)
    print(f"Created {len(segments)} note segments")
    
    # Process each segment
    print("Processing segments (synthetic technique pattern and pitch detection)...")
    notes_data = []

    # Build synthetic S/P/M pattern:
    # - Alternate between runs of S and P
    # - Each run has 1–3 notes chosen randomly
    # - Always insert a single M between an S-run and a P-run
    techniques = []
    current_base = 'S'
    idx = 0
    total = len(segments)
    while idx < total:
        # Run of S or P
        run_len = random.randint(1, 3)
        for _ in range(run_len):
            if idx >= total:
                break
            techniques.append(current_base)
            idx += 1

        # Insert mute between S and P runs if space left
        if idx < total:
            techniques.append('M')
            idx += 1

        # Alternate base between S and P
        current_base = 'P' if current_base == 'S' else 'S'

    # Truncate in case we overshot
    techniques = techniques[:total]

    for i, ((start_time, end_time, segment), technique) in enumerate(zip(segments, techniques)):
        if i % 10 == 0:
            print(f"  Processing segment {i+1}/{len(segments)}")
        
        # Detect pitch (still best-effort, but technique is synthetic)
        pitch_hz = detect_pitch(segment, sr)
        
        # Calculate duration
        duration = end_time - start_time
        
        notes_data.append({
            'start_time': start_time,
            'duration': duration,
            'pitch_hz': pitch_hz,
            'technique': technique
        })
    
    print(f"Processed {len(notes_data)} notes")
    print(f"Technique distribution: S={sum(1 for n in notes_data if n['technique']=='S')}, "
          f"P={sum(1 for n in notes_data if n['technique']=='P')}, "
          f"M={sum(1 for n in notes_data if n['technique']=='M')}")
    
    # Generate MusicXML
    if output_dir is None:
        output_dir = os.path.dirname(mp3_path)
    os.makedirs(output_dir, exist_ok=True)
    
    base_name = os.path.splitext(os.path.basename(mp3_path))[0]
    output_path = os.path.join(output_dir, f"{base_name}_sheet_music.musicxml")
    
    print(f"Generating MusicXML (bpm={bpm}, key={key_signature})...")
    generate_musicxml(notes_data, output_path, bpm=bpm, key_signature=key_signature)
    print("Done!")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Generate sheet music with technique annotations from bass MP3 file'
    )
    parser.add_argument(
        'mp3_file',
        type=str,
        help='Path to input MP3 file'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        default=None,
        help='Output directory for MusicXML file (default: same as input file)'
    )
    parser.add_argument(
        '--bpm',
        type=float,
        default=120.0,
        help='Tempo in beats per minute (default: 120)'
    )
    parser.add_argument(
        '--key',
        type=str,
        default=None,
        help='Key signature, e.g. "G minor"'
    )
    
    args = parser.parse_args()
    
    if not os.path.exists(args.mp3_file):
        print(f"Error: File not found: {args.mp3_file}")
        sys.exit(1)
    
    try:
        process_audio_file(args.mp3_file, args.output, bpm=args.bpm, key_signature=args.key)
    except Exception as e:
        print(f"Error processing file: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
