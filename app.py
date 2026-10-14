import os
import tempfile
import numpy as np
import streamlit as st
import whisper
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer

from src.constants import SUBCONSTRUCTS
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
    get_avg_and_max_tree_depth_simple
)
from src.audio_processing import (
    count_long_pauses_from_audio,
    get_pitch_range,
    get_articulation_rate,
    calculate_mlr,
    analyze_prosody_simple,
    process_audio_file
)
from src.model_service import (
    check_model_availability,
    load_prediction_models,
    predict_all_subconstructs_and_cefr,
    build_comprehensive_feature_dict
)
from src.ui import (
    render_header,
    render_speech_prompt,
    render_topic_settings,
    render_sidebar,
    render_empty_state,
    render_analysis_results
)

# Page configuration
st.set_page_config(
    page_title="I-Speak Automated Speech Assessment",
    page_icon="🎙️",
    layout="wide"
)

DEFAULT_REF_TOPIC = (
    "Talk about university courses, discussing both enjoyable and difficult subjects, "
    "and comparing practical skills versus theoretical knowledge in higher education."
)

# ============================================================
# LAZY-LOADED CACHED RESOURCES
# Models and heavy data are loaded once in RAM on demand
# ============================================================

@st.cache_resource(show_spinner=False)
def get_whisper_model():
    """Lazy-load Whisper model once into memory"""
    try:
        return whisper.load_model("tiny")
    except Exception:
        return None

@st.cache_resource(show_spinner=False)
def get_sbert_model():
    """Lazy-load SentenceTransformer model once into memory"""
    for model_name in ['all-MiniLM-L6-v2', 'stsb-roberta-large', 'all-mpnet-base-v2']:
        try:
            return SentenceTransformer(model_name)
        except Exception:
            continue
    return None

@st.cache_resource(show_spinner=False)
def get_cached_reference_data():
    """Load CEFR vocabulary database and pre-indexed dictionary"""
    return load_reference_data()

@st.cache_resource(show_spinner=False)
def get_cached_prediction_models():
    """Load Random Forest subconstruct & CEFR classification models"""
    return load_prediction_models()

@st.cache_resource(show_spinner=False)
def get_cached_stopwords():
    """Ensure NLTK stopwords and punkt exist on disk"""
    download_nltk_resources()
    try:
        return set(stopwords.words('english'))
    except Exception:
        return set()

# ============================================================
# MAIN APPLICATION
# ============================================================

def main():
    render_header()
    
    # Fast non-blocking check (<1ms) so the initial page renders instantly
    model_status, available_count = check_model_availability()
    
    render_speech_prompt()
    
    # Mobile & desktop settings
    ref_topic = render_topic_settings(DEFAULT_REF_TOPIC)
    render_sidebar(ref_topic, model_status, has_models=(available_count > 0))
    
    # Audio upload section
    st.header("Audio Upload & Analysis")
    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=['wav', 'mp3', 'm4a', 'flac'],
        help="Upload spoken audio for automated CEFR assessment"
    )
    
    if uploaded_file is None:
        render_empty_state()
        return

    st.info(f"📁 **Selected Audio:** {uploaded_file.name} ({uploaded_file.size / 1024:.1f} KB)")
    
    if st.button("Start Assessment", type="primary"):
        temp_audio_path = None
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                temp_audio_path = tmp_file.name
                
            with st.spinner("Processing speech sample..."):
                # 0. Lazy initialize cached models (cached in RAM after first execution)
                status_text.text("Initializing assessment models...")
                progress_bar.progress(10)
                whisper_model = get_whisper_model()
                if whisper_model is None:
                    st.error("❌ Failed to initialize Whisper speech-to-text model. Please ensure torch and whisper are installed.")
                    return
                    
                sbert = get_sbert_model()
                cefr_df, idioms_english, cefr_dict = get_cached_reference_data()
                loaded_models, _ = get_cached_prediction_models()
                get_cached_stopwords()
                
                # 1. Audio transcription & single audio load
                status_text.text("Transcribing speech with Whisper...")
                progress_bar.progress(25)
                result, original_text, duration, mfcc_sim, audio_data = process_audio_file(temp_audio_path, whisper_model)
                
                if result is None or not original_text.strip():
                    st.error("❌ No clear speech detected in the audio file. Please re-record and try again.")
                    return
                
                # 2. Acoustic & prosodic extraction (Reuses preloaded audio_data tuple: NO redundant disk reloads!)
                status_text.text("Extracting acoustic and prosodic features...")
                progress_bar.progress(45)
                audio_input = audio_data if audio_data is not None else temp_audio_path
                pause_freq = count_long_pauses_from_audio(audio_input)
                pitch_range = get_pitch_range(audio_input)
                articulation = get_articulation_rate(result)
                mlr = calculate_mlr(result)
                prosody = analyze_prosody_simple(audio_input)
                
                # 3. Linguistic & NLP extraction (Using O(1) cefr_dict lookup)
                status_text.text("Analyzing vocabulary, grammar, and fluency...")
                progress_bar.progress(70)
                coherence = compute_semantic_coherence(original_text, sbert)
                token_count, type_count, ttr = calculate_ttr(original_text)
                wpm, wps, total_words = speech_rate(original_text, duration)
                flu = linking_discourse_filled_counts(original_text)
                sim = calculate_bert_topic_similarity(original_text, ref_topic, sbert)
                acc, err_count, _ = grammar_accuracy_textblob(original_text)
                found_idioms = find_idioms_in_text(original_text, idioms_english)
                word_levels = map_words_to_cefr(original_text, cefr_dict)
                cefr_counts = count_cefr_distribution(word_levels)
                bundles = count_all_lexical_bundles(original_text)
                syn_count, syn_pairs = count_synonym_variations(original_text)
                avg_depth, max_depth = get_avg_and_max_tree_depth_simple(original_text)
                
                # 4. Feature dictionary compilation
                status_text.text("Compiling 46 features...")
                progress_bar.progress(85)
                data = build_comprehensive_feature_dict(
                    uploaded_file, original_text, duration, mfcc_sim, coherence,
                    pause_freq, token_count, type_count, ttr, pitch_range,
                    articulation, mlr, prosody, wpm, wps, total_words, flu,
                    sim, err_count, found_idioms, cefr_counts, bundles,
                    syn_count, avg_depth, max_depth
                )
                
                # 5. Model prediction
                status_text.text("Predicting subconstructs and CEFR score...")
                progress_bar.progress(95)
                if loaded_models:
                    predictions, final_feature_array = predict_all_subconstructs_and_cefr(data, loaded_models)
                else:
                    predictions = {name: 0 for name in list(SUBCONSTRUCTS.keys()) + ["CEFR"]}
                    final_feature_array = np.zeros(46)
                    
                progress_bar.progress(100)
                status_text.empty()
                progress_bar.empty()
                
                # 6. Render results
                render_analysis_results(
                    data, predictions, final_feature_array,
                    loaded_models, uploaded_file, ref_topic
                )
                
        except Exception as e:
            st.error(f"❌ Error during assessment: {e}")
        finally:
            if temp_audio_path and os.path.exists(temp_audio_path):
                try:
                    os.unlink(temp_audio_path)
                except Exception:
                    pass

if __name__ == "__main__":
    main()
