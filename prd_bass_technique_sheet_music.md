# Product Requirements Document: Bass Technique Sheet Music Generation

## 1. Introduction / Overview

This feature allows a user to upload an **MP3 file of bass guitar playing** and receive **generated sheet music** with **playing technique annotations** over each note. Specifically, the system will annotate notes with **S (Slap)**, **P (Pop)**, or **M (Muted / Ghost Note)** based on predictions from an **already-trained machine learning model**.

The goal of this feature is to bridge the gap between audio-based bass performances and readable musical notation, enabling bass players to study slap bass grooves and technique-heavy passages without manually transcribing techniques.

This PRD explicitly covers **offline (non-live) MP3 input only** and **sheet music generation only**. The machine learning model and dataset already exist and are treated as a black box.

---

## 2. Goals

1. Allow users to upload an MP3 file containing bass guitar audio.
2. Automatically segment the audio into note-level events.
3. Assign a technique label (**S / P / M**) to each detected note using the existing trained model.
4. Generate **MusicXML** sheet music representing the detected notes.
5. Display **S / P / M text annotations above each note** in the generated sheet music.
6. Ensure the output can be imported into common notation software (e.g., MuseScore).

---

## 3. User Stories

- **As a bass player**, I want to upload a slap bass recording and see which notes are slapped, popped, or muted so I can learn the technique.
- **As a student**, I want sheet music with technique labels so I don’t have to infer slap patterns by ear.
- **As a developer**, I want clear output rules so I can generate notation without understanding music theory deeply.

---

## 4. Functional Requirements

1. The system must allow the user to upload an MP3 file.
2. The system must load the entire MP3 file offline (no microphone or streaming input).
3. The system must perform onset detection to identify note boundaries.
4. The system must extract audio segments corresponding to each detected note.
5. The system must run inference on each note segment using the **existing trained technique classification model**.
6. The system must assign exactly one technique label per note: `S`, `P`, or `M`.
7. The system must perform pitch detection for each note on a best-effort basis.
8. The system must generate a **MusicXML file** representing the detected notes.
9. The system must place a **text annotation above each note** indicating its technique label (`S`, `P`, or `M`).
10. The system must save the generated MusicXML file for user download.

---

## 5. Non-Goals (Out of Scope)

The following are explicitly **out of scope** for this feature:

- Live audio or microphone input
- Real-time or streaming transcription
- Retraining, fine-tuning, or modifying the machine learning model
- Any machine learning experimentation
- UI polish or a visual sheet music editor
- Support for instruments other than bass guitar

---

## 6. Design Considerations (Optional)

- Technique annotations should appear **above the staff**, directly over the associated note.
- The annotations should be plain text (`S`, `P`, `M`) with no custom symbols or engraving rules.
- No assumption should be made about clef changes or advanced notation conventions.

---

## 7. Technical Considerations (Optional)

- The ML model is **already trained** and must be used as-is.
- The model expects **note-level audio segments** as input.
- Onset detection and segmentation should be handled prior to model inference.
- Pitch detection may use an existing algorithm (e.g., YIN or equivalent).
- MusicXML generation should use a standard Python library (e.g., music21).
- The system should tolerate pitch errors without failing.

---

## 8. Success Metrics

- A MusicXML file is generated without errors from a valid MP3 input.
- Technique annotations (`S`, `P`, `M`) appear above every detected note.
- The output MusicXML can be opened successfully in standard notation software.
- Users can visually identify slap vs pop vs muted notes without listening to the audio.

---

## 9. Open Questions

- How should overlapping or extremely short notes be handled?
- Should repeated identical technique labels be visually grouped or left per-note?
- Should tempo be inferred globally or derived purely from onset timing?

---

**Filename:** `prd-bass-technique-sheet-music.md`
**Location:** `/tasks/`

