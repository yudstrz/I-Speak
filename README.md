# I-Speak: Automated Speech Assessment

I-Speak is a Streamlit application that transcribes spoken English audio, extracts 39 acoustic and linguistic features, scores seven speaking subconstructs, and estimates an overall CEFR proficiency level (A1 to C2).

## Overview

- **Speech Transcription**: Uses OpenAI Whisper (`tiny`, CPU) to transcribe uploaded English audio.
- **Subconstruct Scoring**: Random Forest models predict seven subconstructs:
  - **Fluency**: WPM, WPS, mean length of run (MLR), long pauses, and filled pauses.
  - **Pronunciation**: Articulation rate, pitch range, and MFCC similarity against synthetic speech.
  - **Prosody**: Pitch mean/std dev, RMS energy contours, and vocal prominences.
  - **Coherence and Cohesion**: Adjacent-sentence semantic coherence, linking words, and discourse markers.
  - **Topic Relevance**: Sentence-transformer similarity against the reference prompt.
  - **Complexity**: CEFR vocabulary distribution (A1 to C2), idioms, lexical bundles (n-grams), synonym variations, and syntactic depth proxy.
  - **Accuracy**: Spelling/grammar error estimation via TextBlob.
- **CEFR Classification**: Combines the seven subconstruct scores to predict an overall CEFR level (A1 to C2).
- **Responsive UI**: Works with Streamlit light and dark themes, supports audio preview, preserves results across reruns, and exports CSV reports.

## Project Structure

```text
I-Speak/
├── app.py                      # Primary Streamlit application entry point
├── ispeak.py                   # Compatibility bridge that delegates to app.py
├── src/
│   ├── __init__.py             # Package metadata
│   ├── constants.py            # Paths, feature order, CEFR map, lexical lists
│   ├── audio_processing.py     # Whisper transcription, pauses, pitch, prosody, MFCC
│   ├── nlp_features.py         # SBERT coherence/topic, TTR, CEFR vocab, idioms, grammar
│   ├── model_service.py        # HDF5 Random Forest model loader and inference pipeline
│   ├── ai_feedback.py          # Optional OpenAI -> Gemini -> rule-based summary fallback
│   └── ui.py                   # Minimalist Streamlit UI and CSV export
├── models/                     # Pretrained Random Forest models (.h5)
├── data/                       # Reference CEFR word list and idioms (.csv)
├── .streamlit/config.toml      # Streamlit server and theme configuration
├── .devcontainer/              # Dev container configuration
├── Dockerfile                  # Container build configuration
├── packages.txt                # System packages for Linux deployment
├── requirements.txt            # Python dependencies
├── CHANGELOG.md                # Release notes
└── LICENSE                     # MIT License
```

## Prerequisites

- **Python**: 3.9 to 3.12 (Docker image uses Python 3.9).
- **System Libraries**: `ffmpeg` and `libsndfile1` (required for decoding audio formats such as `.mp3`, `.m4a`, and `.flac`).
  - **Ubuntu / Debian**: `sudo apt install ffmpeg libsndfile1`
  - **macOS**: `brew install ffmpeg libsndfile`
  - **Windows**: `winget install Gyan.FFmpeg`

## Local Setup

```bash
git clone https://github.com/yudstrz/I-Speak.git
cd I-Speak

python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

# Recommended on CPU-only machines to avoid downloading large CUDA builds
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

By default, Streamlit serves the app at `http://localhost:8501`.

## Docker

```bash
docker build -t ispeak:latest .
docker run -p 8501:8501 ispeak:latest
```

## Feature Pipeline

The inference pipeline builds a 46-value feature array:

1. **Numerical features (1 to 39)**: Acoustic, prosodic, fluency, lexical, coherence, topic relevance, and grammar measurements.
2. **Subconstruct scores (40 to 46)**: Predictions from the seven Random Forest subconstruct models.
3. **Final output**: Overall CEFR level predicted from the seven subconstruct scores.

## Optional AI Summary

After scoring, the app generates a concise summary and coaching feedback using this fallback chain:

1. OpenAI Chat Completions (`OPENAI_API_KEY`: `OPENAI_MODEL` → `OPENAI_MODEL_PINNED` → `OPENAI_FALLBACK_MODEL`, skipping `auto`)
2. Gemini (`GEMINI_API_KEY`: `GEMINI_MODEL` → `GEMINI_MODEL_PINNED` → `GEMINI_FALLBACK_MODEL`)
3. Local rule-based summary derived directly from the extracted scores and metrics

Copy `.env.example` to `.env` for local runs, or add the keys in **Streamlit Community Cloud → App Settings → Secrets**. Never commit `.env` or real API keys.

## Privacy and External Requests

- Uploaded audio files are written to a temporary file for processing and deleted immediately after analysis completes.
- No audio files, transcripts, or results are stored permanently by the application.
- **External network calls**:
  - First run downloads the Whisper `tiny` weights, `sentence-transformers/all-MiniLM-L6-v2`, and NLTK data packages (`punkt`, `punkt_tab`, `wordnet`) into local caches.
  - MFCC pronunciation comparison sends up to the first 30 words of the transcript to Google Text-to-Speech (`gTTS`). If offline or blocked, MFCC similarity falls back to `0.0` and analysis still completes.
- Do not commit personal recordings, generated `.csv` exports, or `.env` files to version control.

## Known Limitations

- Grammar error counts use `TextBlob.correct()`, which is a spelling-based heuristic and can be slow on long transcripts.
- Syntactic tree depth is estimated with a lightweight heuristic rather than a full dependency parser.
- Running Whisper, SentenceTransformers, and Librosa locally is CPU- and memory-intensive; audio clips between 30 and 120 seconds work best.
- Pretrained `.h5` files in `models/` contain pickled scikit-learn estimators. Only load model files from sources you trust.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
