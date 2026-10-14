# I-Speak: Automated Speech Assessment System 🎙️

An automated speech scoring and CEFR proficiency classification system built with **Streamlit**, **OpenAI Whisper**, **Librosa**, and **Scikit-Learn Random Forest models**.

---

## 🌟 Key Features

- **End-to-End Speech Analysis**: Transcribes user speech audio and extracts 39 numerical acoustic, prosodic, and linguistic features.
- **7 Subconstruct Predictions**:
  - **Fluency**: Speech rate (WPM, WPS), long pause frequencies, Mean Length of Run (MLR).
  - **Pronunciation**: Articulation rate, pitch range, MFCC acoustic similarity.
  - **Prosody**: Mean pitch, energy contours (RMS), vocal prominences.
  - **Coherence & Cohesion**: Sentence-level semantic coherence, linking words, discourse markers.
  - **Topic Relevance**: SBERT cosine similarity against a configurable reference topic.
  - **Complexity**: CEFR vocabulary distribution (A1–C2), academic lexical bundles (n-grams), idioms, synonym variations, syntactic depth.
  - **Accuracy**: Grammar error detection and accuracy percentage.
- **CEFR Level Classification**: Predicts final Common European Framework of Reference level (A1 to C2).
- **Responsive UI**: Optimized for both desktop and mobile viewports with theme support (Light & Dark modes).
- **CSV Data Export**: Export the complete 46-feature array and detailed assessment reports for research and downstream analytics.

---

## 📁 Project Architecture

```
I-Speak/
├── app.py                      # Primary Streamlit application entry point
├── ispeak.py                   # Backward compatibility bridge (delegates to app.py)
├── src/                        # Modular application source code
│   ├── __init__.py             # Package descriptor
│   ├── constants.py            # Feature orders, CEFR mapping, lexical bundle lexicons
│   ├── audio_processing.py     # Whisper transcription, pitch, pauses, MLR, prosody
│   ├── nlp_features.py         # SBERT embeddings, TTR, CEFR vocabulary, idioms, grammar
│   ├── model_service.py        # Random Forest H5 model loader & 46-feature prediction
│   └── ui.py                   # Responsive UI layout, metric cards, 46-feature table
├── models/                     # Trained Random Forest classification models (.h5)
│   ├── Accuracy_rf_classification.h5
│   ├── CEFR_rf_classification.h5
│   ├── Coherence_and_Cohesion_rf_classification.h5
│   ├── Complexity_rf_classification.h5
│   ├── Fluency_rf_classification.h5
│   ├── Pronunciation_rf_classification.h5
│   ├── Prosody_rf_classification.h5
│   └── Topic_Relevance_rf_classification.h5
├── data/                       # Reference corpora & linguistic lexicons (.csv)
│   ├── English_CEFR_Words.csv
│   └── idioms_english.csv
├── .streamlit/
│   └── config.toml             # Streamlit server & theme configuration
├── .devcontainer/              # VS Code Dev Container settings
├── Dockerfile                  # Production container definition
├── requirements.txt            # Python dependencies
├── packages.txt                # Linux audio system packages (ffmpeg, libsndfile)
├── CHANGELOG.md                # Version release notes
└── LICENSE                     # Open source license
```

---

## 🚀 Quickstart

### 1. Prerequisites
- **Python 3.9 - 3.11**
- **FFmpeg** and **libsndfile** installed on your system:
  - **Ubuntu / Debian**: `sudo apt install ffmpeg libsndfile1`
  - **macOS**: `brew install ffmpeg libsndfile`
  - **Windows**: Install via `winget install Gyan.FFmpeg` or chocolatey.

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/yudstrz/I-Speak.git
cd I-Speak

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Run Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🐳 Running with Docker

You can build and run the application in an isolated Docker container:

```bash
# Build Docker image
docker build -t ispeak:latest .

# Run container on port 8501
docker run -p 8501:8501 ispeak:latest
```

---

## 📊 Extracted Features (46 Total)

The model pipeline evaluates 46 continuous and categorical dimensions:
1. **Metadata (1–3)**: Sample code, Link, Transcript.
2. **Numerical Acoustic & Linguistic Features (4–42)**: 39 extracted measurements across speech tempo, pauses, pitch variation, lexical richness, grammar, and n-grams.
3. **Subconstruct Prediction Scores (43–49)**: Fluency, Pronunciation, Prosody, Coherence, Topic Relevance, Complexity, Accuracy.
4. **Target (50)**: CEFR Assessment Level.

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.