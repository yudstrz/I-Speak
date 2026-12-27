from html import escape
import numpy as np
import pandas as pd
import streamlit as st

from src.constants import CEFR_MAPPING, NUMERICAL_FEATURES_ORDER, SUBCONSTRUCTS

MINIMAL_CSS = """
<style>
.block-container {
    max-width: 960px;
    padding-top: clamp(2.25rem, 4vw, 3.25rem);
    padding-bottom: 3rem;
}

.ispeak-header {
    padding-bottom: 1.25rem;
    border-bottom: 1px solid color-mix(in srgb, var(--text-color) 14%, transparent);
    margin-bottom: 1.75rem;
}

.ispeak-title {
    font-size: clamp(1.75rem, 3.2vw, 2.25rem);
    font-weight: 700;
    letter-spacing: -0.025em;
    line-height: 1.15;
    margin: 0;
    color: var(--text-color);
}

.ispeak-subtitle {
    margin: 0.45rem 0 0 0;
    font-size: 0.98rem;
    line-height: 1.5;
    color: color-mix(in srgb, var(--text-color) 76%, var(--background-color));
}

.ispeak-prompt {
    border: 1px solid color-mix(in srgb, var(--text-color) 16%, transparent);
    border-radius: 10px;
    padding: 1rem 1.15rem;
    background: var(--secondary-background-color);
    margin-bottom: 1.25rem;
}

.ispeak-label {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: color-mix(in srgb, var(--text-color) 72%, var(--background-color));
    margin-bottom: 0.4rem;
}

.ispeak-prompt p {
    margin: 0;
    font-size: 0.96rem;
    line-height: 1.55;
    color: var(--text-color);
}

.ispeak-verdict {
    border: 1px solid color-mix(in srgb, var(--text-color) 18%, transparent);
    border-radius: 12px;
    padding: clamp(1.15rem, 2.8vw, 1.65rem);
    background: var(--secondary-background-color);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1.25rem;
    margin: 0.75rem 0 1.5rem 0;
}

.ispeak-cefr {
    font-size: clamp(2.5rem, 5vw, 3.25rem);
    font-weight: 700;
    line-height: 1;
    letter-spacing: -0.03em;
    color: #168C8C;
    font-variant-numeric: tabular-nums;
}

.ispeak-verdict-meta {
    font-size: 0.88rem;
    color: color-mix(in srgb, var(--text-color) 76%, var(--background-color));
    margin-top: 0.35rem;
    font-variant-numeric: tabular-nums;
}

.ispeak-verdict-stats {
    display: flex;
    flex-wrap: wrap;
    gap: 1.25rem 1.75rem;
}

.ispeak-stat-value {
    font-size: 1.2rem;
    font-weight: 600;
    color: var(--text-color);
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
}

.ispeak-stat-label {
    font-size: 0.78rem;
    color: color-mix(in srgb, var(--text-color) 72%, var(--background-color));
    margin-top: 0.2rem;
}

.ispeak-transcript {
    font-size: 0.98rem;
    line-height: 1.65;
    max-width: 72ch;
    color: var(--text-color);
    padding: 0.9rem 1.1rem;
    border: 1px solid color-mix(in srgb, var(--text-color) 14%, transparent);
    border-radius: 10px;
    background: var(--background-color);
}

.ispeak-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-top: 0.5rem;
}

.ispeak-tag {
    font-size: 0.82rem;
    padding: 0.2rem 0.55rem;
    border-radius: 6px;
    border: 1px solid color-mix(in srgb, var(--text-color) 18%, transparent);
    background: var(--secondary-background-color);
    color: var(--text-color);
}

.ispeak-scope-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 0.9rem;
    margin-top: 0.75rem;
}

.ispeak-scope-item {
    border-top: 1px solid color-mix(in srgb, var(--text-color) 14%, transparent);
    padding-top: 0.65rem;
}

.ispeak-scope-item strong {
    display: block;
    font-size: 0.9rem;
    color: var(--text-color);
    margin-bottom: 0.2rem;
}

.ispeak-scope-item span {
    font-size: 0.84rem;
    line-height: 1.45;
    color: color-mix(in srgb, var(--text-color) 76%, var(--background-color));
}

[data-testid="stAudioInput"] div:has(> [data-testid="stAudioInputActionButton"]) {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-shrink: 0;
}

[data-testid="stAudioInputActionButton"] {
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 0.4rem !important;
    width: auto !important;
    min-width: 84px !important;
    min-height: 44px !important;
    padding: 0 0.9rem !important;
    border-radius: 8px !important;
    border: 1.5px solid color-mix(in srgb, var(--text-color) 28%, transparent) !important;
    background: var(--background-color) !important;
    color: var(--text-color) !important;
    font-size: 0.9rem !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
    margin: 0 !important;
    cursor: pointer !important;
}

[data-testid="stAudioInputActionButton"] svg {
    width: 1.15rem !important;
    height: 1.15rem !important;
    flex-shrink: 0 !important;
}

[data-testid="stAudioInputActionButton"][aria-label="Record"] {
    background: #0F6E6E !important;
    border-color: #0F6E6E !important;
    color: #FFFFFF !important;
}

[data-testid="stAudioInputActionButton"][aria-label="Record"]:hover {
    background: #0B5656 !important;
    border-color: #0B5656 !important;
}

[data-testid="stAudioInputActionButton"][aria-label="Stop recording"] {
    background: #B42318 !important;
    border-color: #B42318 !important;
    color: #FFFFFF !important;
}

[data-testid="stAudioInputActionButton"][aria-label="Stop recording"]:hover {
    background: #912018 !important;
    border-color: #912018 !important;
}

[data-testid="stAudioInputActionButton"][aria-label="Play"]:hover,
[data-testid="stAudioInputActionButton"][aria-label="Pause"]:hover,
[data-testid="stAudioInputActionButton"][aria-label="Reset"]:hover {
    border-color: #168C8C !important;
    color: #168C8C !important;
}

[data-testid="stAudioInputActionButton"][aria-label="Record"]::after {
    content: "Record";
}

[data-testid="stAudioInputActionButton"][aria-label="Stop recording"]::after {
    content: "Stop";
}

[data-testid="stAudioInputActionButton"][aria-label="Play"]::after {
    content: "Play";
}

[data-testid="stAudioInputActionButton"][aria-label="Pause"]::after {
    content: "Pause";
}

[data-testid="stAudioInputActionButton"][aria-label="Reset"]::after {
    content: "Reset";
}

[data-testid="stAudioInputWaveformTimeCode"] {
    font-variant-numeric: tabular-nums;
    font-size: 0.9rem;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    font-variant-numeric: tabular-nums;
}

button[kind="primary"],
button[kind="secondary"],
[data-testid="stDownloadButton"] button {
    min-height: 44px;
    border-radius: 8px;
}

button:focus-visible,
textarea:focus-visible,
input:focus-visible,
[role="tab"]:focus-visible {
    outline: 2px solid var(--primary-color) !important;
    outline-offset: 2px !important;
}

@media (max-width: 640px) {
    .ispeak-verdict {
        flex-direction: column;
        align-items: flex-start;
    }
    .ispeak-verdict-stats {
        gap: 1rem 1.4rem;
    }
    [data-testid="stAudioInputActionButton"] {
        min-width: 0 !important;
        padding: 0 0.65rem !important;
        font-size: 0.82rem !important;
    }
}
</style>
"""


def _render_tags(title: str, items: list, limit: int = 10):
    if not items:
        return
    pills = "".join(f'<span class="ispeak-tag">{escape(str(item))}</span>' for item in items[:limit])
    st.markdown(f"**{title}**")
    st.markdown(f'<div class="ispeak-tags">{pills}</div>', unsafe_allow_html=True)


def render_header():
    """Inject minimal theme-safe stylesheet and render page header."""
    st.markdown(MINIMAL_CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="ispeak-header">
            <h1 class="ispeak-title">I-Speak v1</h1>
            <p class="ispeak-subtitle">Automated English speech assessment and CEFR proficiency scoring across seven subconstructs.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_speech_prompt():
    """Render minimal speech prompt block."""
    st.markdown(
        """
        <div class="ispeak-prompt">
            <div class="ispeak-label">Speaking prompt</div>
            <p>"Talk about the university course you enjoyed the most, describe one course you found difficult, and explain whether you think universities should focus more on practical skills or theoretical knowledge."</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_topic_settings(default_topic: str):
    """Single source of truth for topic and scoring settings (mobile and desktop)."""
    with st.expander("Assessment settings", expanded=False):
        ref_topic = st.text_area(
            "Reference topic for semantic similarity",
            value=default_topic,
            height=96,
            help="Used to measure how closely the transcript matches the assigned prompt.",
        )
        scoring_mode = st.radio(
            "Scoring method",
            ["Rubric (calibrated)", "Pretrained RF (.h5)"],
            horizontal=True,
            help=(
                "Rubric uses normalized acoustic and linguistic thresholds (monotonic, length-adjusted). "
                "Pretrained RF uses the original .h5 Random Forest models trained on ~78-116 samples each."
            ),
        )
    return ref_topic, scoring_mode


def render_sidebar(model_status: list, available_count: int, total_count: int):
    """Render compact sidebar with model readiness and feature spec (no duplicate topic box)."""
    st.sidebar.markdown("### System status")
    st.sidebar.metric("Models ready", f"{available_count} / {total_count}")

    with st.sidebar.expander("Model files", expanded=False):
        for status in model_status:
            st.sidebar.caption(status)

    if available_count == 0:
        st.sidebar.warning("No prediction models found in models/. Only raw features will be returned.")

    st.sidebar.divider()
    st.sidebar.markdown("### Assessment spec")
    st.sidebar.caption(
        f"{len(NUMERICAL_FEATURES_ORDER)} numerical features + "
        f"{len(SUBCONSTRUCTS)} subconstruct scores = "
        f"{len(NUMERICAL_FEATURES_ORDER) + len(SUBCONSTRUCTS)} total features."
    )
    st.sidebar.caption("Audio formats: WAV, MP3, M4A, FLAC (max 50 MB).")


def render_empty_state():
    """Render concise guidance before an audio file is uploaded."""
    st.markdown(
        """
        <div class="ispeak-scope-grid">
            <div class="ispeak-scope-item">
                <strong>Recommended audio</strong>
                <span>30 to 120 seconds of clear spoken English in WAV, MP3, M4A, or FLAC.</span>
            </div>
            <div class="ispeak-scope-item">
                <strong>Fluency &amp; delivery</strong>
                <span>Speech rate, pauses, mean length of run, pitch variation, and energy.</span>
            </div>
            <div class="ispeak-scope-item">
                <strong>Language &amp; structure</strong>
                <span>Coherence, topic relevance, CEFR vocabulary, idioms, bundles, and grammar.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_analysis_results(
    data,
    predictions,
    final_feature_array,
    loaded_models,
    file_name,
    ref_topic,
    ai_feedback=None,
    duration_warning="",
    scoring_mode="Rubric (calibrated)",
):
    """Render calm, scannable assessment results with progressive disclosure."""
    if duration_warning:
        st.warning(duration_warning)

    cefr_raw = predictions.get("CEFR", 0)
    cefr_score = int(cefr_raw) if isinstance(cefr_raw, (int, float, np.integer, np.floating)) else 0
    cefr_label = CEFR_MAPPING.get(cefr_score, "N/A") if loaded_models else "N/A"
    expected_val = predictions.get("CEFR_expected")
    if loaded_models and expected_val is not None:
        meta_line = f"Score {cefr_score}/5 (expected {expected_val:.2f}) · {escape(file_name)}"
    elif loaded_models:
        meta_line = f"Score {cefr_score}/5 · {escape(file_name)}"
    else:
        meta_line = f"Feature extraction only · {escape(file_name)}"

    st.markdown(
        f"""
        <div class="ispeak-verdict">
            <div>
                <div class="ispeak-label">Estimated CEFR level</div>
                <div class="ispeak-cefr">{escape(cefr_label)}</div>
                <div class="ispeak-verdict-meta">{meta_line}</div>
            </div>
            <div class="ispeak-verdict-stats">
                <div>
                    <div class="ispeak-stat-value">{data['Durasi (s)']:.1f}s</div>
                    <div class="ispeak-stat-label">Duration</div>
                </div>
                <div>
                    <div class="ispeak-stat-value">{data['Total Words']}</div>
                    <div class="ispeak-stat-label">Words</div>
                </div>
                <div>
                    <div class="ispeak-stat-value">{data['WPM']:.0f}</div>
                    <div class="ispeak-stat-label">WPM</div>
                </div>
                <div>
                    <div class="ispeak-stat-value">{data['Grammar Errors']}</div>
                    <div class="ispeak-stat-label">Grammar flags</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if loaded_models:
        st.subheader("Subconstruct scores")
        sub_rows = []
        for sub_name in SUBCONSTRUCTS:
            val = predictions.get(sub_name, 0)
            score_val = int(val) if isinstance(val, (int, float, np.integer, np.floating)) else 0
            sub_rows.append(
                {
                    "Subconstruct": sub_name,
                    "Score": score_val,
                    "Level": CEFR_MAPPING.get(score_val, "Unknown"),
                }
            )

        pred_df = pd.DataFrame(sub_rows)
        col_table, col_chart = st.columns([1, 1.2], gap="large")
        with col_table:
            st.dataframe(pred_df, use_container_width=True, hide_index=True)
        with col_chart:
            st.bar_chart(pred_df.set_index("Subconstruct")[["Score"]], color="#168C8C")
        if scoring_mode == "Pretrained RF (.h5)":
            st.caption(
                "Scored with pretrained Random Forest models (probability-weighted expectations, "
                "trained on ~78-116 balanced samples each)."
            )
        else:
            st.caption(
                "Scored with the normalized CEFR rubric (length- and duration-adjusted metrics). "
                "Switch to Pretrained RF (.h5) in Assessment settings to compare the original models."
            )
    else:
        st.info("Prediction models are not loaded. Showing extracted features only.")

    st.subheader("Summary and feedback")
    if ai_feedback and ai_feedback.get("text"):
        with st.container(border=True):
            st.markdown(ai_feedback["text"])
    else:
        st.info("Summary not available for this run.")

    st.subheader("Transcript")
    st.markdown(
        f'<div class="ispeak-transcript">{escape(data["Transkrip"])}</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Detailed analysis")
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
        ["Fluency", "Pronunciation", "Prosody", "Coherence", "Relevance", "Complexity", "Accuracy"]
    )

    flu = data.get("flu_details", {})
    bundles = data.get("bundles_details", {})
    cefr_counts = data.get("cefr_word_levels", {})

    with tab1:
        c1, c2, c3 = st.columns(3)
        c1.metric("WPM", f"{data['WPM']:.1f}")
        c2.metric("WPS", f"{data['WPS']:.2f}")
        c3.metric("Mean length of run", f"{data['MLR']:.2f}")
        c4, c5 = st.columns(2)
        c4.metric("Long pauses (>0.5s)", data["Pause Freq"])
        c5.metric("Filled pauses", data["Filled Pauses"])
        _render_tags("Detected filled pauses", flu.get("filled_pauses_found", []))

    with tab2:
        c1, c2, c3 = st.columns(3)
        c1.metric("Articulation rate", f"{data['Articulation Rate']:.2f} w/s")
        c2.metric("Pitch range", f"{data['Pitch Range (Hz)']:.1f} Hz")
        c3.metric("MFCC similarity", f"{data['MFCC (%)']:.1f}%")

    with tab3:
        c1, c2, c3 = st.columns(3)
        c1.metric("Mean pitch", f"{data['Mean Pitch']:.1f} Hz")
        c2.metric("Pitch std dev", f"{data['Stdev Pitch']:.1f} Hz")
        c3.metric("Prominences", data["Num Prominences"])
        c4, c5 = st.columns(2)
        c4.metric("Mean energy (RMS)", f"{data['Mean Energy']:.4f}")
        c5.metric("Energy std dev", f"{data['Stdev Energy']:.4f}")

    with tab4:
        c1, c2, c3 = st.columns(3)
        c1.metric("Semantic coherence", f"{data['Semantic Coherence (%)']:.1f}%")
        c2.metric("Linking words", data["Linking Count"])
        c3.metric("Discourse markers", data["Discourse Count"])
        _render_tags("Linking words found", flu.get("linking_words_found", []))
        _render_tags("Discourse markers found", flu.get("discourse_markers_found", []))

    with tab5:
        st.metric("Topic similarity", f"{data['Topic Similarity (%)']:.1f}%")
        st.caption(f"Reference topic: {ref_topic}")

    with tab6:
        c1, c2, c3 = st.columns(3)
        c1.metric("Type-token ratio", f"{data['TTR']:.2f}")
        c2.metric("Tokens / Types", f"{data['Token Count']} / {data['Type Count']}")
        c3.metric("Idioms found", data["Idioms Found"])
        c4, c5, c6 = st.columns(3)
        c4.metric("Bigram bundles", data["Bigram Count"])
        c5.metric("Trigram bundles", data["Trigram Count"])
        c6.metric("Fourgram bundles", data["Fourgram Count"])
        st.caption(
            f"Syntactic depth proxy: avg {data['Avg Tree Depth']:.2f}, max {data['Max Tree Depth']:.2f}"
        )

        cefr_levels = ["A1", "A2", "B1", "B2", "C1", "C2", "UNKNOWN"]
        cefr_chart_data = pd.DataFrame(
            {
                "CEFR Level": cefr_levels,
                "Word Count": [cefr_counts.get(level, 0) for level in cefr_levels],
            }
        )
        if cefr_chart_data["Word Count"].sum() > 0:
            st.caption("Vocabulary distribution by CEFR level")
            st.bar_chart(cefr_chart_data.set_index("CEFR Level"), color="#168C8C")

        _render_tags("Idioms found", data.get("found_idioms_list", []), limit=5)
        _render_tags("Key bigrams", bundles.get("bigram_matches", []), limit=5)

    with tab7:
        c1, c2 = st.columns(2)
        acc_score = (
            ((data["Total Words"] - data["Grammar Errors"]) / data["Total Words"] * 100.0)
            if data["Total Words"] > 0
            else 0.0
        )
        c1.metric("Estimated accuracy", f"{acc_score:.1f}%")
        c2.metric("Estimated errors", data["Grammar Errors"])

    st.divider()

    # Export & progressive disclosure for the full 46-feature vector
    all_feature_names = NUMERICAL_FEATURES_ORDER + list(SUBCONSTRUCTS.keys())
    padded_array = (
        np.pad(final_feature_array, (0, 46 - len(final_feature_array)), "constant")
        if len(final_feature_array) < 46
        else final_feature_array[:46]
    )
    complete_feature_df = pd.DataFrame(
        {
            "No": range(1, 47),
            "Feature Name": all_feature_names,
            "Value": padded_array,
            "Type": ["Numerical"] * 39 + ["Subconstruct"] * 7,
        }
    )

    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    full_results = (
        {**data, **predictions, "final_feature_array": final_feature_array.tolist()}
        if loaded_models
        else data
    )
    csv_complete = pd.DataFrame([full_results]).to_csv(index=False)
    csv_features = complete_feature_df.to_csv(index=False)

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        label="Download full report (CSV)",
        data=csv_complete,
        file_name=f"speech_analysis_{file_name}_{timestamp}.csv",
        mime="text/csv",
        use_container_width=True,
    )
    dl2.download_button(
        label="Download 46 features (CSV)",
        data=csv_features,
        file_name=f"feature_array_{file_name}_{timestamp}.csv",
        mime="text/csv",
        use_container_width=True,
    )

    with st.expander("View all 46 extracted features", expanded=False):
        st.dataframe(complete_feature_df, use_container_width=True, hide_index=True)
