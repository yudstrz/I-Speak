import pickle
import h5py
import numpy as np

from src.constants import (
    MODEL_FILES,
    SUBCONSTRUCTS,
    NUMERICAL_FEATURES_ORDER,
    get_model_path
)

def load_model_from_h5(filepath, key_name=None):
    """Load pickled scikit-learn model serialized inside HDF5 container"""
    try:
        with h5py.File(filepath, "r") as f:
            if key_name is None:
                key_name = list(f.keys())[0]
            model_bytes = bytes(f[key_name][()])
            model = pickle.loads(model_bytes)
        return model
    except Exception:
        return None

def check_model_availability():
    """Quickly verify model file presence on disk without unpickling heavy files (< 1ms)"""
    model_status = []
    available = 0
    for name, filename in MODEL_FILES.items():
        filepath = get_model_path(filename)
        if filepath.exists():
            model_status.append(f"{name}: ready")
            available += 1
        else:
            model_status.append(f"{name}: file not found")
    return model_status, available

def load_prediction_models():
    """Load all 8 Random Forest classification models from models/ directory"""
    loaded_models = {}
    model_status = []
    
    for name, filename in MODEL_FILES.items():
        filepath = get_model_path(filename)
        if filepath.exists():
            key_name = "rf_cefr" if name == "CEFR" else "rf_clf"
            model = load_model_from_h5(filepath, key_name)
            if model is not None:
                loaded_models[name] = model
                model_status.append(f"{name}: ready")
            else:
                model_status.append(f"{name}: failed to load")
        else:
            model_status.append(f"{name}: file not found")
    
    return loaded_models, model_status

def extract_features_from_data(data: dict) -> np.ndarray:
    """Extract the 39 numerical features in the exact expected model order"""
    features = []
    for feature_name in NUMERICAL_FEATURES_ORDER:
        if feature_name in data:
            features.append(float(data[feature_name]))
        else:
            features.append(0.0)
    return np.array(features, dtype=float)

def _predict_expected_score(model, X: np.ndarray):
    """
    Compute probability-weighted expected ordinal score (0..5) from a Random Forest.
    Smooths noisy 6-class tie flips produced by small balanced training sets.
    """
    if hasattr(model, "predict_proba") and hasattr(model, "classes_"):
        proba = model.predict_proba(X)[0]
        classes = np.asarray(model.classes_, dtype=float)
        expected = float(np.dot(classes, proba))
        rounded = int(np.clip(round(expected), 0, 5))
        return rounded, expected, proba
    raw = int(model.predict(X)[0])
    return raw, float(raw), None


def predict_subconstruct(data: dict, model, feature_names: list) -> int:
    """Predict a single subconstruct score using its relevant feature vector"""
    try:
        X = np.array([[data[feat] for feat in feature_names]])
        rounded, _, _ = _predict_expected_score(model, X)
        return rounded
    except Exception:
        return 0

def predict_all_subconstructs_and_cefr(data: dict, loaded_models: dict):
    """
    Predict all 7 subconstruct scores and final CEFR level.
    Returns:
        tuple: (predictions_dict, final_46_feature_array)
    """
    predictions = {}
    
    try:
        # Step 1: Predict each subconstruct (7 scores)
        subconstruct_scores = []
        for sub_name, feature_names in SUBCONSTRUCTS.items():
            if sub_name in loaded_models:
                try:
                    score = predict_subconstruct(data, loaded_models[sub_name], feature_names)
                    predictions[sub_name] = score
                    subconstruct_scores.append(score)
                except Exception:
                    predictions[sub_name] = 0
                    subconstruct_scores.append(0)
            else:
                predictions[sub_name] = 0
                subconstruct_scores.append(0)
        
        # Step 2: Predict CEFR level using expected probability score across the 7 subconstruct scores
        if "CEFR" in loaded_models:
            try:
                X_cefr = np.array(subconstruct_scores).reshape(1, -1)
                model_cefr = loaded_models["CEFR"]
                cefr_score, cefr_expected, cefr_proba = _predict_expected_score(model_cefr, X_cefr)
                predictions["CEFR"] = cefr_score
                predictions["CEFR_expected"] = round(cefr_expected, 2)
                if cefr_proba is not None:
                    predictions["CEFR_confidence"] = round(float(np.max(cefr_proba)) * 100.0, 1)
            except Exception:
                predictions["CEFR"] = 0
        else:
            predictions["CEFR"] = 0
        
        # Step 3: Combine 39 numerical features and 7 subconstruct scores = 46 total features
        numerical_features = extract_features_from_data(data)
        final_feature_array = np.concatenate([numerical_features, np.array(subconstruct_scores, dtype=float)])
        
        return predictions, final_feature_array
        
    except Exception:
        default_predictions = {name: 0 for name in list(SUBCONSTRUCTS.keys()) + ["CEFR"]}
        default_features = np.zeros(46)
        return default_predictions, default_features

def _interp_score(value: float, xp: list, fp: list) -> float:
    """Piecewise-linear interpolation clamped to [0, 5] for monotonic rubric scoring."""
    return float(np.clip(np.interp(float(value), xp, fp), 0.0, 5.0))


def predict_with_rubric(data: dict):
    """
    Transparent, duration- and length-normalized CEFR speaking rubric (0..5).
    Used as the calibrated default when the original labeled dataset is unavailable
    for retraining the pickled Random Forest models.
    """
    words_raw = int(data.get("Total Words", 0))
    dur_raw = float(data.get("Durasi (s)", 0.0))
    if words_raw <= 0 or dur_raw <= 0:
        zeros = {name: 0 for name in list(SUBCONSTRUCTS.keys()) + ["CEFR"]}
        zeros["CEFR_expected"] = 0.0
        return zeros, np.concatenate([extract_features_from_data(data), np.zeros(7)])

    words = float(words_raw)
    minutes = max(dur_raw / 60.0, 1e-6)

    wpm = float(data.get("WPM", 0.0))
    pauses_per_min = float(data.get("Pause Freq", 0.0)) / minutes
    filled_per_100 = float(data.get("Filled Pauses", 0.0)) / words * 100.0
    mlr = float(data.get("MLR", 0.0))

    # Fluency: reward steady pace (125-160 WPM), low hesitation, longer runs
    fluency = float(np.mean([
        _interp_score(wpm, [45, 75, 105, 130, 155, 195], [0.4, 1.5, 2.5, 3.8, 4.7, 3.6]),
        _interp_score(pauses_per_min, [1.0, 3.5, 7.0, 12.0, 20.0], [4.8, 3.9, 2.8, 1.5, 0.4]),
        _interp_score(filled_per_100, [0.5, 2.5, 5.0, 8.5, 14.0], [4.8, 3.8, 2.5, 1.4, 0.4]),
        _interp_score(mlr, [3.0, 6.0, 10.0, 15.0, 22.0], [0.5, 1.8, 2.9, 4.0, 4.8]),
    ]))
    if words_raw < 25 or dur_raw < 15.0:
        fluency = min(fluency, 2.2)

    # Pronunciation: MFCC match, pitch range, balanced articulation rate
    pronunciation = float(np.mean([
        _interp_score(float(data.get("MFCC (%)", 0.0)), [30, 48, 60, 72, 84], [0.5, 1.9, 2.9, 3.9, 4.8]),
        _interp_score(float(data.get("Pitch Range (Hz)", 0.0)), [35, 75, 115, 165, 220], [0.5, 1.8, 2.9, 4.0, 4.8]),
        _interp_score(float(data.get("Articulation Rate", 0.0)), [1.0, 1.7, 2.3, 3.1, 4.5], [0.5, 1.9, 3.0, 4.2, 3.8]),
    ]))

    # Prosody: pitch/energy variation and prominence rate per minute
    prom_per_min = float(data.get("Num Prominences", 0.0)) / minutes
    prosody = float(np.mean([
        _interp_score(float(data.get("Stdev Pitch", 0.0)), [6, 16, 28, 42, 58], [0.5, 1.8, 3.0, 4.1, 4.8]),
        _interp_score(float(data.get("Stdev Energy", 0.0)), [0.008, 0.02, 0.035, 0.055, 0.085], [0.5, 1.8, 3.0, 4.1, 4.8]),
        _interp_score(prom_per_min, [2, 8, 15, 25, 36], [0.5, 1.9, 3.1, 4.1, 4.8]),
    ]))

    # Coherence and Cohesion: adjacent coherence + connectors per 100 words
    raw_coh = float(data.get("Semantic Coherence (%)", 0.0))
    transcript = str(data.get("Transkrip", ""))
    sentence_count = max(1, sum(transcript.count(p) for p in ".!?"))
    coh_score = _interp_score(raw_coh, [20, 36, 52, 68, 82], [0.5, 1.8, 2.8, 3.9, 4.8])
    if sentence_count < 2 and words_raw < 35:
        coh_score = min(coh_score, 1.8)
    connectors_per_100 = (float(data.get("Linking Count", 0.0)) + float(data.get("Discourse Count", 0.0))) / words * 100.0
    coherence = float(np.mean([
        coh_score,
        _interp_score(connectors_per_100, [0.5, 2.0, 4.0, 7.0, 10.5], [0.5, 1.8, 2.9, 4.0, 4.8]),
    ]))

    # Topic Relevance: direct monotonic similarity mapping
    topic_relevance = _interp_score(
        float(data.get("Topic Similarity (%)", 0.0)),
        [15, 30, 45, 60, 74, 86],
        [0.3, 1.3, 2.3, 3.3, 4.2, 4.9],
    )

    # Complexity: CEFR vocabulary share, idioms/lexical bundles density, syntactic depth
    known_vocab = max(words - float(data.get("CEFR UNKNOWN", 0.0)), 1.0)
    b1_plus = sum(float(data.get(f"CEFR {lvl}", 0.0)) for lvl in ("B1", "B2", "C1", "C2")) / known_vocab * 100.0
    b2_plus = sum(float(data.get(f"CEFR {lvl}", 0.0)) for lvl in ("B2", "C1", "C2")) / known_vocab * 100.0
    bundles_per_100 = (
        float(data.get("Idioms Found", 0.0))
        + float(data.get("Bigram Count", 0.0))
        + float(data.get("Trigram Count", 0.0))
        + float(data.get("Fourgram Count", 0.0))
    ) / words * 100.0
    complexity = float(np.mean([
        _interp_score(b1_plus, [0, 10, 22, 36, 50], [0.5, 1.7, 2.8, 3.9, 4.8]),
        _interp_score(b2_plus, [0, 4, 10, 20, 32], [0.5, 1.8, 2.9, 3.9, 4.8]),
        _interp_score(bundles_per_100, [0, 1.5, 3.5, 6.5, 10.5], [0.6, 2.0, 3.2, 4.2, 4.9]),
        _interp_score(float(data.get("Avg Tree Depth", 0.0)), [0.7, 1.4, 2.2, 3.2, 4.4], [0.6, 1.9, 3.0, 4.1, 4.8]),
    ]))

    # Accuracy: strictly decreasing with grammar/spelling error rate %
    err_rate = float(data.get("Grammar Errors", 0.0)) / words * 100.0
    accuracy = _interp_score(err_rate, [0.5, 2.5, 5.5, 10.0, 16.0, 24.0], [4.9, 4.2, 3.3, 2.3, 1.3, 0.4])

    cont_scores = {
        "Fluency": fluency,
        "Pronunciation": pronunciation,
        "Prosody": prosody,
        "Coherence and Cohesion": coherence,
        "Topic Relevance": topic_relevance,
        "Complexity": complexity,
        "Accuracy": accuracy,
    }
    weights = {
        "Fluency": 0.20,
        "Pronunciation": 0.14,
        "Prosody": 0.10,
        "Coherence and Cohesion": 0.14,
        "Topic Relevance": 0.14,
        "Complexity": 0.14,
        "Accuracy": 0.14,
    }
    ordered_names = list(SUBCONSTRUCTS.keys())
    expected_cefr = float(sum(cont_scores[k] * weights[k] for k in ordered_names))
    predictions = {name: int(np.clip(round(cont_scores[name]), 0, 5)) for name in ordered_names}
    # Strict band cutoffs avoid over-grading beginner and intermediate samples
    predictions["CEFR"] = int(np.searchsorted([0.85, 1.85, 2.95, 3.85, 4.55], expected_cefr))
    predictions["CEFR_expected"] = round(expected_cefr, 2)

    numerical_features = extract_features_from_data(data)
    sub_array = np.array([predictions[name] for name in ordered_names], dtype=float)
    final_feature_array = np.concatenate([numerical_features, sub_array])
    return predictions, final_feature_array


def build_comprehensive_feature_dict(uploaded_file, original_text, duration, mfcc_sim,
                                    coherence, pause_freq, token_count, type_count, ttr,
                                    pitch_range, articulation, mlr, prosody, wpm, wps,
                                    total_words, flu, sim, err_count, found_idioms,
                                    cefr_counts, bundles, syn_count, avg_depth, max_depth):
    """
    Construct standardized 42-feature dictionary (3 metadata + 39 numerical features)
    plus auxiliary diagnostic objects.
    """
    sample_code = uploaded_file.name.rsplit('.', 1)[0] if '.' in uploaded_file.name else uploaded_file.name
    
    data = {
        # Metadata (No 1-3)
        "Sample code": sample_code,
        "link": "N/A",
        "Transkrip": original_text,

        # Fluency (No 4, 13, 21, 22, 23, 26)
        "Durasi (s)": float(duration),
        "MLR": float(mlr),
        "WPM": float(wpm),
        "WPS": float(wps),
        "Total Words": int(total_words),
        "Filled Pauses": int(flu.get('filled_count', 0)),

        # Pronunciation (No 5, 11, 12)
        "MFCC (%)": float(mfcc_sim),
        "Pitch Range (Hz)": float(pitch_range),
        "Articulation Rate": float(articulation),

        # Prosody (No 14-20)
        "Mean Pitch": float(prosody.get('mean_pitch', 0)),
        "Stdev Pitch": float(prosody.get('stdev_pitch', 0)),
        "Mean Energy": float(prosody.get('mean_energy', 0)),
        "Stdev Energy": float(prosody.get('stdev_energy', 0)),
        "Num Prominences": int(prosody.get('num_prominences', 0)),
        "Prominence Dist Mean": float(prosody.get('mean_distance_between_prominence', 0)),
        "Prominence Dist Std": float(prosody.get('std_distance_between_prominence', 0)),

        # Coherence & Cohesion (No 6, 24, 25)
        "Semantic Coherence (%)": float(coherence),
        "Linking Count": int(flu.get('linking_count', 0)),
        "Discourse Count": int(flu.get('discourse_count', 0)),

        # Topic Relevance (No 27)
        "Topic Similarity (%)": float(sim),

        # Accuracy (No 28)
        "Grammar Errors": int(err_count),

        # Complexity (No 7-10, 29-42)
        "Pause Freq": int(pause_freq),
        "Token Count": int(token_count),
        "Type Count": int(type_count),
        "TTR": float(ttr),
        "Idioms Found": int(len(found_idioms)),
        "CEFR A1": int(cefr_counts.get("A1", 0)),
        "CEFR A2": int(cefr_counts.get("A2", 0)),
        "CEFR B1": int(cefr_counts.get("B1", 0)),
        "CEFR B2": int(cefr_counts.get("B2", 0)),
        "CEFR C1": int(cefr_counts.get("C1", 0)),
        "CEFR C2": int(cefr_counts.get("C2", 0)),
        "CEFR UNKNOWN": int(cefr_counts.get("UNKNOWN", 0)),
        "Bigram Count": int(bundles.get('bigram_count', 0)),
        "Trigram Count": int(bundles.get('trigram_count', 0)),
        "Fourgram Count": int(bundles.get('fourgram_count', 0)),
        "Synonym Variations": int(syn_count),
        "Avg Tree Depth": float(avg_depth),
        "Max Tree Depth": float(max_depth),

        # Auxiliary display structures
        "found_idioms_list": found_idioms,
        "bundles_details": bundles,
        "flu_details": flu,
        "cefr_word_levels": cefr_counts
    }
    return data
