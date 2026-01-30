# Bass Technique Sheet Music Generator v2

This module processes MP3 files of bass guitar playing, detects notes, classifies playing techniques (Slap/Pop/Muted), and generates MusicXML sheet music with technique annotations.

## Features

- **MP3 File Processing**: Loads and processes entire MP3 files offline
- **Note Detection**: Uses onset detection to identify note boundaries
- **Technique Classification**: Classifies each note as Slap (S), Pop (P), or Muted (M) using a pre-trained Random Forest model
- **Pitch Detection**: Detects the pitch of each note using YIN algorithm
- **MusicXML Generation**: Generates MusicXML files with technique annotations above each note

## Requirements

Install dependencies from the root `requirements.txt`:

```bash
pip install -r requirements.txt
```

Key dependencies:
- librosa (audio processing)
- music21 (MusicXML generation)
- scikit-learn (model inference)
- joblib (model loading)
- numpy

## Usage

### Command Line

```bash
cd v2
python app.py <path_to_mp3_file> [-o output_directory]
```

Example:
```bash
python app.py "FLEA SOLO.mp3" -o output
```

This will:
1. Load the MP3 file
2. Detect note onsets
3. Segment the audio into notes
4. Classify each note's technique
5. Detect pitch for each note
6. Generate MusicXML file with annotations

The output MusicXML file will be saved as `<input_filename>_sheet_music.musicxml` in the specified output directory (or same directory as input if not specified).

### Module Structure

- **`app.py`**: Main entry point with command-line interface
- **`audio_processor.py`**: Audio loading, onset detection, segmentation, and pitch detection
- **`model_inference.py`**: Model loading and technique classification
- **`musicxml_generator.py`**: MusicXML score generation with annotations
- **`utils.py`**: Utility functions (label mapping, pitch conversion)

## Model

The system uses a pre-trained Random Forest classifier (`random_forest_slap_classifier.pkl`) located in the parent directory. The model:
- Takes MFCC features (13 coefficients) extracted from audio segments
- Outputs technique labels: ST (Slap Thumb), SP (Slap Pop), MU (Muted)
- Labels are automatically mapped to PRD format: S, P, M

## Output Format

The generated MusicXML file contains:
- Bass clef staff
- Notes with detected pitches
- Technique annotations (S/P/M) above each note
- Proper timing and duration based on detected onsets

The MusicXML can be opened in standard notation software like MuseScore, Finale, or Sibelius.

## Notes

- The system assumes a default tempo of 120 BPM for timing conversion
- Very short audio segments (< 0.01 seconds) are filtered out
- Notes without valid pitch detection are skipped
- The model expects audio at 44100 Hz sample rate
