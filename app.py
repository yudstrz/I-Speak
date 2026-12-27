import os
import random
import tempfile
import numpy as np
import streamlit as st

from src.constants import SPEAKING_PROMPTS, SUBCONSTRUCTS
from src.nlp_features import (
    download_nltk_resources,
    load_reference_data,
    compute_semantic_coherence,
    calculate_ttr,
    calculate_bert_topic_similarity,
    linking_discourse_filled_counts,
    speech_rate,
    grammar_accuracy_textblob,
    find_idioms_in_text,
    map_words_to_cefr,
    count_cefr_distribution,
    count_all_lexical_bundles,
    count_synonym_variations,
    get_avg_and_max_tree_depth_simple,
)
from src.audio_processing import (
    count_long_pauses_from_audio,
    get_articulation_rate,
    calculate_mlr,
    analyze_prosody_simple,
    process_audio_file,
)
from src.model_service import (
    check_model_availability,
    load_prediction_models,
    predict_all_subconstructs_and_cefr,
    predict_with_rubric,
    build_comprehensive_feature_dict,
)
from src.ai_feedback import generate_ai_feedback
from src.ui import (
    render_header,
    render_speech_prompt,
    render_topic_settings,
    render_sidebar,
    render_empty_state,
    render_analysis_results,
)

st.set_page_config(
    page_title="I-Speak v1",
    layout="centered",
    initial_sidebar_state="collapsed",
)

MIN_DURATION_BLOCK_S = 10.0
MIN_WORDS_BLOCK = 15
RECOMMENDED_DURATION_S = 30.0
RECOMMENDED_WORDS = 40


# ============================================================
# LAZY-LOADED CACHED RESOURCES
# Heavy libraries (torch, whisper, sentence_transformers) are imported
# inside cached loaders so the initial page renders immediately.
# ============================================================

@st.cache_resource(show_spinner=False)
def get_whisper_model():
    """Import and lazy-load Whisper tiny model once into memory."""
    try:
        import whisper

        return whisper.load_model("tiny")
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def get_sbert_model():
    """Import and lazy-load SentenceTransformer once into memory."""
    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        return None

    for model_name in ("all-MiniLM-L6-v2", "stsb-roberta-large", "all-mpnet-base-v2"):
        try:
            return SentenceTransformer(model_name)
        except Exception:
            continue
    return None


@st.cache_resource(show_spinner=False)
def get_cached_reference_data():
    """Load CEFR vocabulary database and pre-indexed dictionary."""
    return load_reference_data()


@st.cache_resource(show_spinner=False)
def get_cached_prediction_models():
    """Load Random Forest subconstruct and CEFR classification models."""
    return load_prediction_models()


@st.cache_resource(show_spinner=False)
def ensure_nltk_data():
    """Ensure required NLTK datasets exist locally once per server session."""
    return download_nltk_resources()


def run_assessment(uploaded_file, ref_topic, scoring_mode="Rubric (calibrated)"):
    """Execute the full speech assessment pipeline and return the result bundle."""
    temp_audio_path = None
    try:
        suffix = os.path.splitext(uploaded_file.name)[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            temp_audio_path = tmp_file.name

        with st.status("Analyzing speech sample...", expanded=True) as status:
            st.write("Loading models")
            whisper_model = get_whisper_model()
            if whisper_model is None:
                status.update(label="Whisper model unavailable", state="error")
                st.error("Failed to initialize Whisper. Verify that torch and openai-whisper are installed.")
                return None

            sbert = get_sbert_model()
            _, idioms_english, cefr_dict = get_cached_reference_data()
            loaded_models, _ = get_cached_prediction_models()
            ensure_nltk_data()

            st.write("Transcribing audio")
            result, original_text, duration, mfcc_sim, audio_data = process_audio_file(
                temp_audio_path, whisper_model
            )
            if result is None or not original_text.strip():
                status.update(label="No clear speech detected", state="error")
                st.error("No clear speech was detected in the audio file. Try a clearer recording.")
                return None

            word_count = len(original_text.split())
            if duration < MIN_DURATION_BLOCK_S or word_count < MIN_WORDS_BLOCK:
                status.update(label="Recording too short", state="error")
                st.error(
                    f"Sample is too short for a valid assessment ({duration:.1f}s, {word_count} words). "
                    f"Please record or upload at least {int(RECOMMENDED_DURATION_S)} seconds of clear spoken English "
                    f"(minimum accepted: {int(MIN_DURATION_BLOCK_S)} seconds and {MIN_WORDS_BLOCK} words)."
                )
                return None

            duration_warning = ""
            if duration < RECOMMENDED_DURATION_S or word_count < RECOMMENDED_WORDS:
                duration_warning = (
                    f"Short sample ({duration:.1f}s, {word_count} words). "
                    f"Use at least {int(RECOMMENDED_DURATION_S)} seconds of continuous speech for more reliable scoring."
                )

            st.write("Extracting acoustic and prosodic features")
            audio_input = audio_data if audio_data is not None else temp_audio_path
            pause_freq = count_long_pauses_from_audio(audio_input)
            articulation = get_articulation_rate(result)
            mlr = calculate_mlr(result)
            prosody = analyze_prosody_simple(audio_input)
            pitch_range = prosody.get("pitch_range", 0.0)

            st.write("Analyzing vocabulary, coherence, and grammar")
            coherence = compute_semantic_coherence(original_text, sbert)
            token_count, type_count, ttr = calculate_ttr(original_text)
            wpm, wps, total_words = speech_rate(original_text, duration)
            flu = linking_discourse_filled_counts(original_text)
            sim = calculate_bert_topic_similarity(original_text, ref_topic, sbert)
            _, err_count, _ = grammar_accuracy_textblob(original_text)
            found_idioms = find_idioms_in_text(original_text, idioms_english)
            word_levels = map_words_to_cefr(original_text, cefr_dict)
            cefr_counts = count_cefr_distribution(word_levels)
            bundles = count_all_lexical_bundles(original_text)
            syn_count, _ = count_synonym_variations(original_text)
            avg_depth, max_depth = get_avg_and_max_tree_depth_simple(original_text)

            data = build_comprehensive_feature_dict(
                uploaded_file, original_text, duration, mfcc_sim, coherence,
                pause_freq, token_count, type_count, ttr, pitch_range,
                articulation, mlr, prosody, wpm, wps, total_words, flu,
                sim, err_count, found_idioms, cefr_counts, bundles,
                syn_count, avg_depth, max_depth,
            )

            st.write("Scoring subconstructs and CEFR level")
            if scoring_mode == "Pretrained RF (.h5)" and loaded_models:
                predictions, final_feature_array = predict_all_subconstructs_and_cefr(
                    data, loaded_models
                )
            elif scoring_mode == "Pretrained RF (.h5)":
                predictions = {name: 0 for name in list(SUBCONSTRUCTS.keys()) + ["CEFR"]}
                final_feature_array = np.zeros(46)
            else:
                predictions, final_feature_array = predict_with_rubric(data)

            st.write("Generating summary and feedback")
            has_scores = (scoring_mode != "Pretrained RF (.h5)") or bool(loaded_models)
            ai_feedback = generate_ai_feedback(
                data, predictions, ref_topic, has_models=has_scores
            )

            status.update(label="Analysis complete", state="complete", expanded=False)

        return {
            "data": data,
            "predictions": predictions,
            "final_feature_array": final_feature_array,
            "has_models": has_scores,
            "file_name": uploaded_file.name,
            "ref_topic": ref_topic,
            "ai_feedback": ai_feedback,
            "duration_warning": duration_warning,
            "scoring_mode": scoring_mode,
        }
    except Exception as exc:
        st.error(f"Error during assessment: {exc}")
        return None
    finally:
        if temp_audio_path and os.path.exists(temp_audio_path):
            try:
                os.unlink(temp_audio_path)
            except Exception:
                pass


def _sync_prompt_state(new_idx: int):
    """Update active prompt index and sync reference topic before widget instantiation."""
    st.session_state["prompt_idx"] = new_idx
    st.session_state["prompt_select"] = new_idx
    st.session_state["ref_topic_input"] = SPEAKING_PROMPTS[new_idx]["reference"]


def _shuffle_prompt():
    """Pick a different random prompt from the built-in bank."""
    current = st.session_state.get("prompt_idx", 0)
    choices = [i for i in range(len(SPEAKING_PROMPTS)) if i != current]
    _sync_prompt_state(random.choice(choices))


def _on_select_prompt():
    """Sync active prompt when chosen manually from the dropdown."""
    _sync_prompt_state(st.session_state["prompt_select"])


def main():
    render_header()

    if "prompt_idx" not in st.session_state:
        _sync_prompt_state(0)

    active_prompt = SPEAKING_PROMPTS[st.session_state["prompt_idx"]]
    render_speech_prompt(active_prompt["prompt"], active_prompt["title"])

    p_col1, p_col2 = st.columns([3, 1], vertical_alignment="bottom")
    with p_col1:
        st.selectbox(
            "Choose speaking prompt",
            options=list(range(len(SPEAKING_PROMPTS))),
            format_func=lambda i: f"{i + 1}. {SPEAKING_PROMPTS[i]['title']}",
            key="prompt_select",
            on_change=_on_select_prompt,
        )
    with p_col2:
        st.button(
            "Another prompt",
            on_click=_shuffle_prompt,
            use_container_width=True,
        )

    model_status, available_count = check_model_availability()
    ref_topic, scoring_mode = render_topic_settings()
    render_sidebar(model_status, available_count, total_count=len(model_status))

    input_mode = st.radio(
        "Audio input method",
        ["Record microphone", "Upload file"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if input_mode == "Record microphone":
        st.caption(
            "Minimum recommended: 30 seconds of spoken English for a valid assessment. "
            "Click Record to start, Stop to finish, and Play/Pause to preview. "
            "Mid-recording pause is not supported by the browser recorder."
        )
        audio_source = st.audio_input(
            "Record spoken English audio (minimum 30 seconds recommended)",
            help="Click Record again after stopping if you want to re-record.",
        )
    else:
        st.caption(
            "Minimum recommended: 30 seconds of spoken English (WAV, MP3, M4A, FLAC) for a valid assessment."
        )
        audio_source = st.file_uploader(
            "Upload spoken English audio (minimum 30 seconds recommended)",
            type=["wav", "mp3", "m4a", "flac"],
            help="Supported formats: WAV, MP3, M4A, FLAC",
        )

    if audio_source is None:
        st.session_state.pop("last_analysis", None)
        st.session_state.pop("last_analysis_key", None)
        render_empty_state()
        return

    # st.audio_input already renders a built-in playback control
    if input_mode == "Upload file":
        st.audio(audio_source)
        st.caption(f"File ready: {audio_source.name} · {audio_source.size / 1024:.1f} KB")
    else:
        st.caption(
            f"Recording ready: {audio_source.name} · {audio_source.size / 1024:.1f} KB. "
            "Use play to preview or click Analyze speech."
        )

    cache_key = (audio_source.name, hash(audio_source.getvalue()), ref_topic, scoring_mode)
    if st.button("Analyze speech", type="primary"):
        result = run_assessment(audio_source, ref_topic, scoring_mode)
        if result is not None:
            st.session_state["last_analysis"] = result
            st.session_state["last_analysis_key"] = cache_key

    # Keep results visible across Streamlit reruns (tab clicks, CSV downloads)
    if (
        "last_analysis" in st.session_state
        and st.session_state.get("last_analysis_key") == cache_key
    ):
        saved = st.session_state["last_analysis"]
        render_analysis_results(
            saved["data"],
            saved["predictions"],
            saved["final_feature_array"],
            saved["has_models"],
            saved["file_name"],
            saved["ref_topic"],
            saved.get("ai_feedback"),
            saved.get("duration_warning", ""),
            saved.get("scoring_mode", "Rubric (calibrated)"),
        )


if __name__ == "__main__":
    main()
