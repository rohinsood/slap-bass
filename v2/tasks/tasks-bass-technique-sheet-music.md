# Task List: Bass Technique Sheet Music Generation

## Project Context

This task list implements the feature described in `prd_bass_technique_sheet_music.md`. The feature allows users to upload an MP3 file of bass guitar playing and receive generated sheet music (MusicXML) with technique annotations (S/P/M) above each note.

### Current Project State (Old Version)
- **app.py**: Real-time microphone input application using `sounddevice` for live audio processing
- **Model**: `random_forest_slap_classifier.pkl` - Random Forest classifier trained on MFCC features
- **Model Input**: MFCC features extracted from audio segments (13 MFCC coefficients averaged)
- **Model Output**: Technique labels (ST=Slap Thumb, SP=Slap Pop, MU=Muted - needs mapping to S/P/M)
- **Dependencies**: librosa, numpy, joblib, sounddevice, scikit-learn

### Key Differences from Old Version
- **Old**: Real-time microphone streaming, processes audio chunks as they arrive
- **New**: Offline MP3 file upload, processes entire file, generates MusicXML output

## Relevant Files

- `v2/app.py` - Main application file for MP3 processing and MusicXML generation
- `v2/audio_processor.py` - Audio processing utilities (onset detection, segmentation, feature extraction)
- `v2/model_inference.py` - Model loading and inference functions
- `v2/musicxml_generator.py` - MusicXML generation with technique annotations
- `v2/utils.py` - Utility functions (label mapping, pitch conversion, etc.)
- `random_forest_slap_classifier.pkl` - Pre-trained model file (from root directory)
- `requirements.txt` - Python dependencies (may need to add music21 for MusicXML)

### Notes

- The model outputs labels: ST (Slap Thumb), SP (Slap Pop), MU (Muted)
- These need to be mapped to: S (Slap), P (Pop), M (Muted) for the PRD
- Model expects MFCC features: 13 coefficients, mean over time axis, shape (1, 13)
- Sample rate: 44100 Hz (standard)

## Instructions for Completing Tasks

**IMPORTANT:** As you complete each task, you must check it off in this markdown file by changing `- [ ]` to `- [x]`. This helps track progress and ensures you don't skip any steps.

Example:
- `- [ ] 1.1 Read file` → `- [x] 1.1 Read file` (after completing)

Update the file after completing each sub-task, not just after completing an entire parent task.

## Tasks

- [x] 0.0 Create feature branch
  - [x] 0.1 Create and checkout a new branch for this feature (e.g., `git checkout -b feature/bass-technique-sheet-music`)
- [x] 1.0 Set up MP3 file upload and audio loading infrastructure
  - [x] 1.1 Create `v2/app.py` as the main entry point
  - [x] 1.2 Implement MP3 file loading function using librosa (load entire file, convert to mono, handle sample rate)
  - [x] 1.3 Add command-line argument parsing or hardcoded path for MP3 file input
  - [ ] 1.4 Test loading the test MP3 file (`v2/FLEA SOLO.mp3`) and verify audio properties (requires librosa installation)
- [x] 2.0 Implement audio segmentation using onset detection
  - [x] 2.1 Create `v2/audio_processor.py` module
  - [x] 2.2 Implement onset detection function using librosa.onset.onset_detect()
  - [x] 2.3 Implement note segmentation function that extracts audio segments between onsets
  - [x] 2.4 Handle edge cases (very short segments, silence filtering)
  - [ ] 2.5 Test onset detection and segmentation on test MP3 file (requires librosa installation)
- [x] 3.0 Implement model inference pipeline for note-level technique classification
  - [x] 3.1 Create `v2/model_inference.py` module
  - [x] 3.2 Implement model loading function (load `random_forest_slap_classifier.pkl` from parent directory)
  - [x] 3.3 Implement MFCC feature extraction function matching the training pipeline (13 MFCCs, mean over time)
  - [x] 3.4 Implement prediction function that takes audio segment and returns technique label
  - [x] 3.5 Create `v2/utils.py` with label mapping function (ST→S, SP→P, MU→M)
  - [ ] 3.6 Test model inference on sample audio segments (requires dependencies)
- [x] 4.0 Implement pitch detection for each detected note segment
  - [x] 4.1 Add pitch detection function to `v2/audio_processor.py` using librosa.yin() or librosa.piptrack()
  - [x] 4.2 Implement pitch-to-MIDI-note conversion utility function
  - [x] 4.3 Handle cases where pitch detection fails (return None or default value)
  - [ ] 4.4 Test pitch detection on sample note segments (requires dependencies)
- [x] 5.0 Generate MusicXML file with notes and technique annotations
  - [x] 5.1 Create `v2/musicxml_generator.py` module
  - [x] 5.2 Install/verify music21 library is available (add to requirements.txt if needed)
  - [x] 5.3 Implement function to create MusicXML score structure (part, staff, clef)
  - [x] 5.4 Implement function to add notes with pitch, duration, and timing
  - [x] 5.5 Implement function to add text annotations above notes (S/P/M labels)
  - [x] 5.6 Implement function to calculate note durations from onset times
  - [ ] 5.7 Test MusicXML generation with sample note data (requires music21 installation)
- [x] 6.0 Create file download/save functionality and integrate end-to-end workflow
  - [x] 6.1 Integrate all modules in `v2/app.py` main function
  - [x] 6.2 Implement end-to-end pipeline: load MP3 → detect onsets → segment → classify → detect pitch → generate MusicXML
  - [x] 6.3 Implement MusicXML file saving functionality (save to `v2/output/` directory)
  - [x] 6.4 Add error handling and logging throughout the pipeline
  - [ ] 6.5 Test complete pipeline on `v2/FLEA SOLO.mp3` (requires all dependencies)
  - [ ] 6.6 Verify generated MusicXML opens correctly in MuseScore or similar software
