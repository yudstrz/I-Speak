# Changelog

All notable changes to the **I-Speak** Automated Speech Assessment system will be documented in this file.

## [1.1.0] - 2026-10-14
### Fixed
- Fixed critical feature array bug where 39 numerical features were zeroed out in prediction pipeline.
- Fixed Dockerfile build failure caused by non-existent `pip install -e .` and `spacy download` commands.
- Fixed Dockerfile entrypoint pointing to non-existent `src/main.py`.

### Changed
- Unified split feature tables (`col_feat1`, `col_feat2`) into a single responsive table to prevent mobile scroll-jacking.
- Converted hardcoded light-theme speech prompt box into a theme-adaptive responsive card supporting both Light and Dark modes.
- Replaced raw JSON dumps in detailed feature tabs with structured, human-readable metric cards and badges.
- Promoted lightweight `all-MiniLM-L6-v2` model in SentenceTransformer loading order to reduce memory footprint and latency.
- Removed unused `openjdk-17-jdk` dependency from `packages.txt` and `Dockerfile`.
- Added in-page topic configuration and audio upload guidelines for better mobile usability.

## [1.0.0] - Initial Release
- Automated speech evaluation based on Whisper transcription, librosa acoustic analysis, and Random Forest classification for 7 subconstructs and CEFR levels.
