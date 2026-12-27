import os
import tempfile
import numpy as np
import librosa
from scipy.signal import find_peaks
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from gtts import gTTS


def _resolve_audio(audio_input, target_sr=16000):
    """Accept either a file path or preloaded (y, sr) tuple to avoid redundant disk I/O."""
    if isinstance(audio_input, tuple) and len(audio_input) == 2:
        y, sr = audio_input
        if target_sr is not None and sr != target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
            sr = target_sr
        return y, sr
    return librosa.load(audio_input, sr=target_sr)


def _extract_pitch_values(y, sr, fmin=50, fmax=400):
    """Vectorized dominant pitch extraction using librosa piptrack."""
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr, fmin=fmin, fmax=fmax)
    if pitches.size == 0:
        return np.array([], dtype=float)
    peak_idx = np.argmax(magnitudes, axis=0)
    cols = np.arange(pitches.shape[1])
    pitch_values = pitches[peak_idx, cols]
    return pitch_values[pitch_values > fmin]


def count_long_pauses_from_audio(audio_input, pause_threshold=0.5):
    """Count long pauses in audio using librosa split."""
    try:
        y, sr = _resolve_audio(audio_input, target_sr=16000)
        intervals = librosa.effects.split(y, top_db=30)
        if len(intervals) < 2:
            return 0
        pauses = (intervals[1:, 0] - intervals[:-1, 1]) / sr
        return int(np.sum(pauses > pause_threshold))
    except Exception:
        return 0


def get_pitch_range(audio_input):
    """Extract pitch range from audio using vectorized piptrack."""
    try:
        y, sr = _resolve_audio(audio_input, target_sr=16000)
        pitch_values = _extract_pitch_values(y, sr)
        return float(np.ptp(pitch_values)) if pitch_values.size else 0.0
    except Exception:
        return 0.0


def get_articulation_rate(result):
    """Calculate articulation rate (words per second) from Whisper segments."""
    segments = result.get("segments", [])
    if not segments:
        return 0.0
    total_words = sum(len(seg.get("text", "").split()) for seg in segments)
    duration = segments[-1]["end"] - segments[0]["start"]
    return float(total_words / duration) if duration > 0 else 0.0


def calculate_mlr(result, pause_threshold=0.5):
    """Calculate Mean Length of Run (MLR) between speech pauses."""
    segments = result.get("segments", [])
    runs, current_run_word_count, prev_end = [], 0, None

    for seg in segments:
        start, end = seg["start"], seg["end"]
        word_count = len(seg.get("text", "").split())

        if prev_end is None or start - prev_end <= pause_threshold:
            current_run_word_count += word_count
        else:
            runs.append(current_run_word_count)
            current_run_word_count = word_count
        prev_end = end

    if current_run_word_count > 0:
        runs.append(current_run_word_count)

    return float(np.mean(runs)) if runs else 0.0


def analyze_prosody_simple(audio_input):
    """Analyze pitch (including range), energy contours, and prominence distances in one pass."""
    try:
        y, sr = _resolve_audio(audio_input, target_sr=16000)

        energy = librosa.feature.rms(y=y)[0]
        mean_energy = float(np.mean(energy))
        stdev_energy = float(np.std(energy))

        # Single vectorized piptrack pass shared by prosody and pitch_range
        pitch_values = _extract_pitch_values(y, sr)
        if pitch_values.size:
            mean_pitch = float(np.mean(pitch_values))
            stdev_pitch = float(np.std(pitch_values))
            pitch_range = float(np.ptp(pitch_values))
        else:
            mean_pitch = 0.0
            stdev_pitch = 0.0
            pitch_range = 0.0

        threshold = mean_energy + stdev_energy
        peaks, _ = find_peaks(energy, height=threshold)
        num_prominences = int(len(peaks))

        if num_prominences > 1:
            distances = np.diff(peaks / sr)
            mean_distance = float(np.mean(distances))
            std_distance = float(np.std(distances))
        else:
            mean_distance = 0.0
            std_distance = 0.0

        return {
            "mean_pitch": mean_pitch,
            "stdev_pitch": stdev_pitch,
            "pitch_range": pitch_range,
            "mean_energy": mean_energy,
            "stdev_energy": stdev_energy,
            "num_prominences": num_prominences,
            "mean_distance_between_prominence": mean_distance,
            "std_distance_between_prominence": std_distance,
        }
    except Exception:
        return {
            "mean_pitch": 0.0,
            "stdev_pitch": 0.0,
            "pitch_range": 0.0,
            "mean_energy": 0.0,
            "stdev_energy": 0.0,
            "num_prominences": 0,
            "mean_distance_between_prominence": 0.0,
            "std_distance_between_prominence": 0.0,
        }


def process_audio_file(audio_path, whisper_model):
    """
    Decode audio once, transcribe with Whisper from the in-memory array, and compute
    MFCC similarity against Google TTS synthetic speech.
    """
    try:
        # Decode audio ONCE into float32 @ 16 kHz and share it with Whisper + librosa
        y1, sr = librosa.load(audio_path, sr=16000)
        y1 = np.asarray(y1, dtype=np.float32)
        dur = float(librosa.get_duration(y=y1, sr=sr))

        result = whisper_model.transcribe(
            y1,
            language="en",
            condition_on_previous_text=False,
            temperature=0.0,
            fp16=False,
        )
        original_text = result.get("text", "").strip()

        if not original_text:
            return None, "", 0.0, 0.0, None

        # ponytail: live gTTS HTTP call adds latency/offline risk; swap for local TTS (e.g. piper/pyttsx3) if offline or low-latency is needed
        cosine_sim = 0.0
        tts_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tts_file:
                tts_path = tts_file.name

            tts_sample = " ".join(original_text.split()[:30])
            gTTS(tts_sample, lang="en", slow=False).save(tts_path)

            y2, _ = librosa.load(tts_path, sr=16000)
            min_length = min(len(y1), len(y2))
            if min_length > 0:
                mfcc1 = StandardScaler().fit_transform(
                    librosa.feature.mfcc(y=y1[:min_length], sr=16000, n_mfcc=13)
                )
                mfcc2 = StandardScaler().fit_transform(
                    librosa.feature.mfcc(y=y2[:min_length], sr=16000, n_mfcc=13)
                )
                max_len = max(mfcc1.shape[1], mfcc2.shape[1])
                pad = lambda m: np.pad(m, ((0, 0), (0, max_len - m.shape[1])), mode="constant")

                cosine_sim = float(
                    cosine_similarity(
                        pad(mfcc1).flatten().reshape(1, -1),
                        pad(mfcc2).flatten().reshape(1, -1),
                    )[0][0]
                    * 100
                )
        except Exception:
            cosine_sim = 0.0
        finally:
            if tts_path and os.path.exists(tts_path):
                try:
                    os.unlink(tts_path)
                except Exception:
                    pass

        return result, original_text, dur, cosine_sim, (y1, sr)
    except Exception:
        return None, "", 0.0, 0.0, None
