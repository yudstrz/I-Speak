import streamlit as st
import pandas as pd
import numpy as np

from src.constants import (
    CEFR_MAPPING,
    NUMERICAL_FEATURES_ORDER,
    SUBCONSTRUCTS
)

def render_header():
    """Render top page header"""
    st.title("I-Speak Automated Speech Assessment")
    st.markdown("---")

def render_speech_prompt():
    """Render responsive speech prompt banner"""
    st.header("Speech Prompt")
    st.info(
        "📝 **Free Speech Topic:**\n\n"
        "> \"Talk about the university course you enjoyed the most, describe one course you found difficult, "
        "and explain whether you think universities should focus more on practical skills or theoretical knowledge.\""
    )

def render_topic_settings(default_topic: str) -> str:
    """Render in-page topic settings for mobile & desktop accessibility"""
    with st.expander("⚙️ Topic & Analysis Settings", expanded=False):
        ref_topic = st.text_area(
            "Reference Topic for Similarity Analysis:",
            value=default_topic,
            height=90,
            help="This topic is used to calculate semantic similarity with your speech transcript"
        )
    return ref_topic

def render_sidebar(ref_topic: str, model_status: list, has_models=True):
    """Render sidebar configuration and model status"""
    st.sidebar.header("🎛️ Configuration")
    st.sidebar.text_area(
        "Reference Topic (Desktop View):",
        value=ref_topic,
        height=100,
        disabled=True,
        help="Edit via 'Topic & Analysis Settings' in the main area"
    )
    
    st.sidebar.subheader("📊 Model Status")
    for status in model_status:
        if "✅" in status:
            st.sidebar.success(status)
        elif "❌" in status:
            st.sidebar.error(status)
        else:
            st.sidebar.warning(status)
            
    if not has_models:
        st.sidebar.warning("⚠️ No prediction models detected in models/ directory.")

    st.sidebar.subheader("🔧 Feature Configuration")
    st.sidebar.info("39 numerical features + 7 subconstruct scores = 46 total features")
    st.sidebar.text(f"Subconstructs: {len(SUBCONSTRUCTS)}")
    st.sidebar.text(f"Numerical features: {len(NUMERICAL_FEATURES_ORDER)}")

def render_empty_state():
    """Render guidance card before an audio file is uploaded"""
    st.markdown("""
    ### 🎙️ Audio Guidelines & Assessment Scope
    - **Supported formats**: `.wav`, `.mp3`, `.m4a`, `.flac`
    - **Optimal duration**: 30 to 120 seconds of continuous spoken English
    - **Evaluated Subconstructs**:
      - **Fluency**: Speed (WPM/WPS), pauses, run length (MLR)
      - **Pronunciation & Prosody**: Articulation rate, pitch variation, vocal energy
      - **Coherence & Topic Relevance**: Discourse markers, semantic flow, topic adherence
      - **Complexity & Accuracy**: CEFR vocabulary levels, idioms, lexical bundles, grammar
    """)

def render_analysis_results(data, predictions, final_feature_array, loaded_models, uploaded_file, ref_topic):
    """Render full analytical results dashboard"""
    st.header("📊 Analysis Results")
    
    # Transcript & duration
    st.subheader("📝 Speech Transcript")
    st.write(f"**Text:** {data['Transkrip']}")
    st.caption(f"Audio Duration: {data['Durasi (s)']:.2f} seconds | File: `{uploaded_file.name}`")
    
    # 2-column layout for Prediction Table and Key Metrics
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🎯 Prediction Scores")
        if loaded_models:
            pred_data = []
            for subconstruct, score in predictions.items():
                score_value = int(score) if isinstance(score, (int, float, np.integer, np.floating)) else 0
                cefr_level = CEFR_MAPPING.get(score_value, "Unknown")
                pred_data.append({
                    'Subconstruct': subconstruct,
                    'Score': score_value,
                    'CEFR Level': cefr_level
                })
            
            try:
                pred_df = pd.DataFrame(pred_data)
                st.dataframe(pred_df, use_container_width=True, hide_index=True)
                
                cefr_score = predictions.get("CEFR", 0)
                if isinstance(cefr_score, (int, float, np.integer, np.floating)):
                    cefr_level = CEFR_MAPPING.get(int(cefr_score), "Unknown")
                    st.success(f"🎖️ **Final CEFR Assessment: {cefr_level}** (Score: {cefr_score})")
                
                # Chart numeric subconstruct scores
                numeric_preds = {k: int(v) for k, v in predictions.items() if isinstance(v, (int, float, np.integer, np.floating))}
                if numeric_preds:
                    pred_chart_df = pd.DataFrame({
                        'Subconstruct': list(numeric_preds.keys()),
                        'Score': list(numeric_preds.values())
                    })
                    st.bar_chart(pred_chart_df.set_index('Subconstruct'))
            except Exception as e:
                st.error(f"Error rendering prediction scores: {e}")
                st.json(predictions)
        else:
            st.info("Prediction models not loaded. Showing feature extraction values only.")

    with col2:
        st.subheader("📈 Key Metrics")
        st.metric("Duration", f"{data['Durasi (s)']:.2f}s")
        st.metric("Word Count", data['Total Words'])
        st.metric("WPM", f"{data['WPM']:.1f}")
        st.metric("Grammar Errors", data['Grammar Errors'])
        st.metric("Topic Similarity", f"{data['Topic Similarity (%)']:.1f}%")
        st.metric("MFCC Similarity", f"{data['MFCC (%)']:.1f}%")

    # Feature array section
    st.subheader("🔢 46-Feature Array")
    try:
        all_feature_names = NUMERICAL_FEATURES_ORDER + list(SUBCONSTRUCTS.keys())
        if len(final_feature_array) < 46:
            padded_array = np.pad(final_feature_array, (0, 46 - len(final_feature_array)), 'constant')
        else:
            padded_array = final_feature_array[:46]
            
        complete_feature_df = pd.DataFrame({
            'No': range(1, 47),
            'Feature Name': all_feature_names,
            'Value': padded_array,
            'Type': ['Numerical'] * 39 + ['Subconstruct'] * 7
        })
        
        st.dataframe(complete_feature_df, use_container_width=True, hide_index=True)
        st.caption(f"Showing all {len(complete_feature_df)} features: 39 Numerical Features + 7 Subconstruct Scores")
        
        csv_features = complete_feature_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Feature Array (CSV)",
            data=csv_features,
            file_name=f"feature_array_{uploaded_file.name}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    except Exception as e:
        st.error(f"Error displaying feature array: {e}")

    # Detailed Subconstruct Tabs
    st.subheader("🔍 Detailed Feature Analysis")
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "Fluency", "Pronunciation", "Prosody", "Coherence", 
        "Relevance", "Complexity", "Accuracy"
    ])
    
    flu = data.get("flu_details", {})
    bundles = data.get("bundles_details", {})
    cefr_counts = data.get("cefr_word_levels", {})
    
    with tab1:
        st.markdown("#### Fluency Indicators")
        f_col1, f_col2, f_col3 = st.columns(3)
        f_col1.metric("WPM", f"{data['WPM']:.1f}")
        f_col2.metric("WPS", f"{data['WPS']:.2f}")
        f_col3.metric("MLR (Mean Run)", f"{data['MLR']:.2f}")
        
        f_col4, f_col5 = st.columns(2)
        f_col4.metric("Pause Frequency (>0.5s)", data['Pause Freq'])
        f_col5.metric("Filled Pauses", data['Filled Pauses'])
        
        if flu.get('filled_pauses_found'):
            st.write("**Detected Filled Pauses:**", ', '.join(f"`{p}`" for p in flu['filled_pauses_found'][:10]))
        with st.expander("🛠️ View Raw Fluency Data"):
            st.json({k: data[k] for k in SUBCONSTRUCTS["Fluency"] if k in data})

    with tab2:
        st.markdown("#### Pronunciation Indicators")
        p_col1, p_col2, p_col3 = st.columns(3)
        p_col1.metric("Articulation Rate", f"{data['Articulation Rate']:.2f} w/s")
        p_col2.metric("Pitch Range", f"{data['Pitch Range (Hz)']:.1f} Hz")
        p_col3.metric("MFCC Acoustic Similarity", f"{data['MFCC (%)']:.1f}%")
        with st.expander("🛠️ View Raw Pronunciation Data"):
            st.json({k: data[k] for k in SUBCONSTRUCTS["Pronunciation"] if k in data})

    with tab3:
        st.markdown("#### Prosody & Intonation Indicators")
        pr_col1, pr_col2, pr_col3 = st.columns(3)
        pr_col1.metric("Mean Pitch", f"{data['Mean Pitch']:.1f} Hz")
        pr_col2.metric("Stdev Pitch", f"{data['Stdev Pitch']:.1f} Hz")
        pr_col3.metric("Prominences Detected", data['Num Prominences'])
        
        pr_col4, pr_col5 = st.columns(2)
        pr_col4.metric("Mean Energy (RMS)", f"{data['Mean Energy']:.4f}")
        pr_col5.metric("Stdev Energy", f"{data['Stdev Energy']:.4f}")
        with st.expander("🛠️ View Raw Prosody Data"):
            st.json({k: data[k] for k in SUBCONSTRUCTS["Prosody"] if k in data})

    with tab4:
        st.markdown("#### Coherence & Cohesion Indicators")
        c_col1, c_col2, c_col3 = st.columns(3)
        c_col1.metric("Semantic Coherence", f"{data['Semantic Coherence (%)']:.1f}%")
        c_col2.metric("Linking Words", data['Linking Count'])
        c_col3.metric("Discourse Markers", data['Discourse Count'])
        
        if flu.get('linking_words_found'):
            st.write("**Linking Words Found:**", ', '.join(f"`{w}`" for w in flu['linking_words_found'][:10]))
        if flu.get('discourse_markers_found'):
            st.write("**Discourse Markers Found:**", ', '.join(f"`{m}`" for m in flu['discourse_markers_found'][:10]))
        with st.expander("🛠️ View Raw Coherence Data"):
            st.json({k: data[k] for k in SUBCONSTRUCTS["Coherence and Cohesion"] if k in data})

    with tab5:
        st.markdown("#### Topic Relevance")
        st.metric("Topic Semantic Similarity", f"{data['Topic Similarity (%)']:.1f}%")
        st.info(f"**Evaluated Against Reference Topic:**\n\n> {ref_topic}")
        with st.expander("🛠️ View Raw Topic Data"):
            st.json({k: data[k] for k in SUBCONSTRUCTS["Topic Relevance"] if k in data})

    with tab6:
        st.markdown("#### Linguistic Complexity Indicators")
        cx_col1, cx_col2, cx_col3 = st.columns(3)
        cx_col1.metric("Type-Token Ratio (TTR)", f"{data['TTR']:.2f}")
        cx_col2.metric("Tokens / Types", f"{data['Token Count']} / {data['Type Count']}")
        cx_col3.metric("Idioms Discovered", data['Idioms Found'])
        
        cx_col4, cx_col5, cx_col6 = st.columns(3)
        cx_col4.metric("Bigram Bundles", data['Bigram Count'])
        cx_col5.metric("Trigram Bundles", data['Trigram Count'])
        cx_col6.metric("Fourgram Bundles", data['Fourgram Count'])
        
        st.caption(f"Syntactic Complexity Proxy: Avg Depth {data['Avg Tree Depth']:.2f} | Max Depth {data['Max Tree Depth']:.2f}")
        
        cefr_levels = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2', 'UNKNOWN']
        cefr_chart_data = pd.DataFrame({
            'CEFR Level': cefr_levels,
            'Word Count': [cefr_counts.get(level, 0) for level in cefr_levels]
        })
        if cefr_chart_data['Word Count'].sum() > 0:
            st.write("**CEFR Word Distribution:**")
            st.bar_chart(cefr_chart_data.set_index('CEFR Level'))
            
        found_idioms = data.get("found_idioms_list", [])
        if found_idioms:
            st.write("**Idioms Found:**", ', '.join(f"`{i}`" for i in found_idioms[:5]))
        if bundles.get('bigram_matches'):
            st.write("**Key Bigrams:**", ', '.join(f"`{b}`" for b in bundles['bigram_matches'][:5]))
        with st.expander("🛠️ View Raw Complexity Data"):
            st.json({k: data[k] for k in SUBCONSTRUCTS["Complexity"] if k in data})

    with tab7:
        st.markdown("#### Grammatical Accuracy")
        acc_col1, acc_col2 = st.columns(2)
        acc_score = ((data['Total Words'] - data['Grammar Errors']) / data['Total Words'] * 100.0) if data['Total Words'] > 0 else 0.0
        acc_col1.metric("Grammar Accuracy", f"{acc_score:.1f}%")
        acc_col2.metric("Estimated Grammar Errors", data['Grammar Errors'])
        with st.expander("🛠️ View Raw Accuracy Data"):
            st.json({k: data[k] for k in SUBCONSTRUCTS["Accuracy"] if k in data})

    # Download complete results CSV
    st.subheader("💾 Download Results")
    if loaded_models:
        full_results = {**data, **predictions}
        full_results["final_feature_array"] = final_feature_array.tolist()
    else:
        full_results = data
        
    results_df = pd.DataFrame([full_results])
    csv_data = results_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Complete Results (CSV)",
        data=csv_data,
        file_name=f"speech_analysis_{uploaded_file.name}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )
