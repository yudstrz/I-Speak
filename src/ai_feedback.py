import os
from pathlib import Path
import requests

from src.constants import BASE_DIR, CEFR_MAPPING, SUBCONSTRUCTS

DEFAULT_OPENAI_MODEL = "auto"
DEFAULT_OPENAI_MODEL_PINNED = "gpt-6.2-sol"
DEFAULT_OPENAI_FALLBACK_MODEL = "gpt-6-luna"
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"
DEFAULT_GEMINI_MODEL_PINNED = "gemini-3.8-flash"
DEFAULT_GEMINI_FALLBACK_MODEL = "gemini-flash-lite-latest"
REQUEST_TIMEOUT_S = 20


def _unique_models(*names: str) -> list:
    """Return ordered unique model names, skipping blanks and 'auto'."""
    seen = set()
    result = []
    for raw in names:
        name = str(raw).strip()
        if not name or name.lower() == "auto" or name in seen:
            continue
        seen.add(name)
        result.append(name)
    return result


def _load_dotenv_values() -> dict:
    """Minimal .env reader so no python-dotenv dependency is needed."""
    values = {}
    env_path = Path(BASE_DIR) / ".env"
    if not env_path.exists():
        return values
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                values[key] = val
    except Exception:
        pass
    return values


def _get_config(name: str, dotenv_cache: dict, default: str = "") -> str:
    """Resolve config from Streamlit secrets, process env, then local .env."""
    try:
        import streamlit as st

        if name in st.secrets:
            val = str(st.secrets[name]).strip()
            if val:
                return val
    except Exception:
        pass

    env_val = os.environ.get(name, "").strip()
    if env_val:
        return env_val

    return dotenv_cache.get(name, default).strip() or default


def _build_prompt(data: dict, predictions: dict, ref_topic: str) -> str:
    """Build a concise, metric-grounded coaching prompt."""
    cefr_level = CEFR_MAPPING.get(int(predictions.get("CEFR", 0)), "Unknown")
    sub_lines = [
        f"- {name}: score {int(predictions.get(name, 0))}/5 ({CEFR_MAPPING.get(int(predictions.get(name, 0)), 'Unknown')})"
        for name in SUBCONSTRUCTS
    ]
    transcript = str(data.get("Transkrip", ""))[:1500]

    return (
        "You are an English speaking assessment coach. Write a concise, objective summary "
        "strictly based on the scores, metrics, and transcript below. Do not invent facts, "
        "do not use emojis, and keep total length under 180 words.\n\n"
        f"Overall CEFR estimate: {cefr_level}\n"
        "Subconstruct scores:\n"
        + "\n".join(sub_lines)
        + "\n\nKey metrics:\n"
        f"- Duration: {data.get('Durasi (s)', 0):.1f}s\n"
        f"- Words: {data.get('Total Words', 0)}, WPM: {data.get('WPM', 0):.1f}\n"
        f"- Long pauses (>0.5s): {data.get('Pause Freq', 0)}, Filled pauses: {data.get('Filled Pauses', 0)}\n"
        f"- Pitch range: {data.get('Pitch Range (Hz)', 0):.1f} Hz, MFCC similarity: {data.get('MFCC (%)', 0):.1f}%\n"
        f"- Semantic coherence: {data.get('Semantic Coherence (%)', 0):.1f}%, Topic similarity: {data.get('Topic Similarity (%)', 0):.1f}%\n"
        f"- TTR: {data.get('TTR', 0):.2f}, Idioms: {data.get('Idioms Found', 0)}, Grammar flags: {data.get('Grammar Errors', 0)}\n"
        f"\nReference topic: {ref_topic}\n"
        f"Transcript: {transcript}\n\n"
        "Format your response with exactly these Markdown headings:\n"
        "### Summary\n(2 short sentences)\n"
        "### Strengths\n(2 bullet points grounded in the scores/transcript)\n"
        "### Areas to improve\n(2 bullet points with concrete next practice actions)"
    )


def _call_openai(prompt: str, api_key: str, model: str) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": 350,
    }
    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=body,
        timeout=REQUEST_TIMEOUT_S,
    )
    resp.raise_for_status()
    payload = resp.json()
    text = payload["choices"][0]["message"]["content"].strip()
    if not text:
        raise ValueError("Empty OpenAI response")
    return text


def _call_gemini(prompt: str, api_key: str, model: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    resp = requests.post(
        url,
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        },
        json={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 450},
        },
        timeout=REQUEST_TIMEOUT_S,
    )
    resp.raise_for_status()
    payload = resp.json()
    parts = payload["candidates"][0]["content"]["parts"]
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise ValueError("Empty Gemini response")
    return text


def _build_rule_based_feedback(data: dict, predictions: dict, has_models: bool) -> str:
    """Deterministic fallback summary when no AI provider responds."""
    cefr_label = CEFR_MAPPING.get(int(predictions.get("CEFR", 0)), "Unknown") if has_models else "N/A"
    wpm = float(data.get("WPM", 0))
    pauses = int(data.get("Pause Freq", 0))
    filled = int(data.get("Filled Pauses", 0))
    grammar = int(data.get("Grammar Errors", 0))
    topic_sim = float(data.get("Topic Similarity (%)", 0))
    coherence = float(data.get("Semantic Coherence (%)", 0))
    ttr = float(data.get("TTR", 0))

    summary = (
        f"Estimated speaking level is **{cefr_label}** based on {data.get('Total Words', 0)} words "
        f"over {data.get('Durasi (s)', 0):.1f} seconds ({wpm:.0f} WPM). "
        if has_models
        else f"Extracted metrics from {data.get('Total Words', 0)} words over {data.get('Durasi (s)', 0):.1f} seconds ({wpm:.0f} WPM). "
    )

    strengths = []
    weaknesses = []

    if has_models:
        ranked = sorted(
            ((name, int(predictions.get(name, 0))) for name in SUBCONSTRUCTS),
            key=lambda x: x[1],
            reverse=True,
        )
        top_name, top_score = ranked[0]
        low_name, low_score = ranked[-1]
        strengths.append(f"Highest subconstruct: **{top_name}** (score {top_score}, {CEFR_MAPPING.get(top_score, 'Unknown')}).")
        weaknesses.append(f"Lowest subconstruct: **{low_name}** (score {low_score}, {CEFR_MAPPING.get(low_score, 'Unknown')}).")

    if 110 <= wpm <= 160:
        strengths.append(f"Steady speaking pace at {wpm:.0f} WPM.")
    elif wpm < 110:
        weaknesses.append(f"Speaking pace is slow ({wpm:.0f} WPM). Practice timed responses to build flow toward 120-150 WPM.")
    else:
        weaknesses.append(f"Speaking pace is fast ({wpm:.0f} WPM). Add brief pauses between ideas for clarity.")

    if filled + pauses >= 5:
        weaknesses.append(f"Detected {pauses} long pauses and {filled} filled pauses. Outline 2-3 bullet points before speaking.")
    if topic_sim < 45:
        weaknesses.append(f"Topic similarity is {topic_sim:.1f}%. Anchor answers more directly to the prompt keywords.")
    elif topic_sim >= 65:
        strengths.append(f"Strong alignment with the prompt ({topic_sim:.1f}% topic similarity).")
    if grammar >= 5:
        weaknesses.append(f"{grammar} potential grammar/spelling flags found. Review sentence structure and verb tense consistency.")
    if ttr >= 0.55:
        strengths.append(f"Good lexical variety (TTR {ttr:.2f}).")
    if coherence >= 60:
        strengths.append(f"Sentences connect smoothly ({coherence:.1f}% semantic coherence).")

    if not strengths:
        strengths.append("Completed full speech response suitable for automated scoring.")
    if not weaknesses:
        weaknesses.append("Maintain consistent pacing and add academic transition phrases to push higher.")

    return (
        f"### Summary\n{summary}\n\n"
        "### Strengths\n" + "\n".join(f"- {s}" for s in strengths[:3]) + "\n\n"
        "### Areas to improve\n" + "\n".join(f"- {w}" for w in weaknesses[:3])
    )


def generate_ai_feedback(data: dict, predictions: dict, ref_topic: str, has_models: bool = True) -> dict:
    """
    Generate summary and coaching feedback with fallback chain:
    OpenAI (primary -> pinned -> fallback) -> Gemini (primary -> pinned -> fallback) -> rule-based summary.
    """
    dotenv_cache = _load_dotenv_values()
    prompt = _build_prompt(data, predictions, ref_topic)

    openai_key = _get_config("OPENAI_API_KEY", dotenv_cache)
    openai_candidates = _unique_models(
        _get_config("OPENAI_MODEL", dotenv_cache, DEFAULT_OPENAI_MODEL),
        _get_config("OPENAI_MODEL_PINNED", dotenv_cache, DEFAULT_OPENAI_MODEL_PINNED),
        _get_config("OPENAI_FALLBACK_MODEL", dotenv_cache, DEFAULT_OPENAI_FALLBACK_MODEL),
    )
    gemini_key = _get_config("GEMINI_API_KEY", dotenv_cache)
    gemini_candidates = _unique_models(
        _get_config("GEMINI_MODEL", dotenv_cache, DEFAULT_GEMINI_MODEL),
        _get_config("GEMINI_MODEL_PINNED", dotenv_cache, DEFAULT_GEMINI_MODEL_PINNED),
        _get_config("GEMINI_FALLBACK_MODEL", dotenv_cache, DEFAULT_GEMINI_FALLBACK_MODEL),
    )

    errors = []

    if openai_key:
        for model in openai_candidates:
            try:
                text = _call_openai(prompt, openai_key, model)
                note = f"Fallback after: {'; '.join(errors)}." if errors else ""
                return {"text": text, "provider": f"OpenAI ({model})", "note": note}
            except Exception as exc:
                errors.append(f"OpenAI {model} ({type(exc).__name__})")

    if gemini_key:
        for model in gemini_candidates:
            try:
                text = _call_gemini(prompt, gemini_key, model)
                note = f"Fallback after: {'; '.join(errors)}." if errors else ""
                return {"text": text, "provider": f"Gemini ({model})", "note": note}
            except Exception as exc:
                errors.append(f"Gemini {model} ({type(exc).__name__})")

    note = "Fallback to metrics summary (" + "; ".join(errors) + ")." if errors else "No AI API key configured."
    return {
        "text": _build_rule_based_feedback(data, predictions, has_models),
        "provider": "Metrics summary",
        "note": note,
    }
