import os
import tempfile
import numpy as np
import librosa
import soundfile as sf
from scipy.signal import find_peaks
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from gtts import gTTS

def _resolve_audio(audio_input, target_sr=16000):
    """Helper to accept either file path or preloaded (y, sr) tuple, avoiding redundant disk I/O"""
    if isinstance(audio_input, tuple) and len(audio_input) == 2:
        y, sr = audio_input
        if target_sr is not None and sr != target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
            sr = target_sr
        return y, sr
    return librosa.load(audio_input, sr=target_sr)

def count_long_pauses_from_audio(audio_input, pause_threshold=0.5):
    """Count long pauses in audio using librosa split"""
    try:
        y, sr = _resolve_audio(audio_input, target_sr=16000)
        intervals = librosa.effects.split(y, top_db=30)
        if len(intervals) < 2:
            return 0
        pauses = []
        for i in range(1, len(intervals)):
            pause_duration = (intervals[i][0] / sr) - (intervals[i-1][1] / sr)
            pauses.append(pause_duration)
        return int(np.sum(np.array(pauses) > pause_threshold))
    except Exception:
        return 0

def get_pitch_range(audio_input):
    """Extract pitch range from audio using librosa piptrack"""
    try:
        y, sr = _resolve_audio(audio_input, target_sr=16000)
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr, fmin=50, fmax=400)
        
        pitch_values = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 50:
                pitch_values.append(pitch)
        
        return float(np.ptp(pitch_values)) if pitch_values else 0.0
    except Exception:
        return 0.0

def get_articulation_rate(result):
    """Calculate articulation rate (words per second) from Whisper segments"""
    segments = result.get("segments", [])
    if not segments:
        return 0.0
    total_words = sum(len(seg.get("text", "").split()) for seg in segments)
    duration = segments[-1]["end"] - segments[0]["start"]
    return float(total_words / duration) if duration > 0 else 0.0

def calculate_mlr(result, pause_threshold=0.5):
    """Calculate Mean Length of Run (MLR) between speech pauses"""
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
    """Analyze pitch, energy contours, and prominence distances"""
    try:
        y, sr = _resolve_audio(audio_input, target_sr=16000)
        
        # Energy features (RMS)
        energy = librosa.feature.rms(y=y)[0]
        mean_energy = float(np.mean(energy))
        stdev_energy = float(np.std(energy))
        
        # Pitch estimation
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr, fmin=50, fmax=400)
        pitch_values = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 50:
                pitch_values.append(pitch)
        
        mean_pitch = float(np.mean(pitch_values)) if pitch_values else 0.0
        stdev_pitch = float(np.std(pitch_values)) if pitch_values else 0.0
        
        # Prominence detection using energy peaks
        threshold = mean_energy + stdev_energy
        peaks, _ = find_peaks(energy, height=threshold)
        num_prominences = int(len(peaks))
        
        if num_prominences > 1:
            peak_times = peaks / sr
            distances = np.diff(peak_times)
            mean_distance = float(np.mean(distances))
            std_distance = float(np.std(distances))
        else:
            mean_distance = 0.0
            std_distance = 0.0
        
        return {
            "mean_pitch": mean_pitch,
            "stdev_pitch": stdev_pitch,
            "mean_energy": mean_energy,
            "stdev_energy": stdev_energy,
            "num_prominences": num_prominences,
            "mean_distance_between_prominence": mean_distance,
            "std_distance_between_prominence": std_distance
        }
    except Exception:
        return {
            "mean_pitch": 0.0, "stdev_pitch": 0.0, "mean_energy": 0.0, "stdev_energy": 0.0,
            "num_prominences": 0, "mean_distance_between_prominence": 0.0, "std_distance_between_prominence": 0.0
        }

def process_audio_file(audio_path, whisper_model):
    """
    Transcribe audio with Whisper, calculate duration, and measure acoustic MFCC similarity
    against Google TTS synthetic speech. Returns preloaded (y, sr) tuple to eliminate redundant I/O.
    """
    try:
        result = whisper_model.transcribe(
            audio_path,
            language="en",
            condition_on_previous_text=False,
            temperature=0.0,
            fp16=False
        )
        original_text = result.get("text", "").strip()
        
        if not original_text:
            return None, "", 0.0, 0.0, None
        
        # Load audio ONCE in memory (16kHz)
        y1, sr = librosa.load(audio_path, sr=16000)
        dur = float(librosa.get_duration(y=y1, sr=sr))
        
        # Generate TTS audio for MFCC comparison (cap to first 30 words for fast synthesis)
        cosine_sim = 0.0
        tts_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tts_file:
                tts_path = tts_file.name
            
            tts_sample = ' '.join(original_text.split()[:30])
            tts = gTTS(tts_sample, lang='en', slow=False)
            tts.save(tts_path)
            
            y2, _ = librosa.load(tts_path, sr=16000)
            min_length = min(len(y1), len(y2))
            y1_trim = y1[:min_length]
            y2_trim = y2[:min_length]
            
            mfcc1 = StandardScaler().fit_transform(librosa.feature.mfcc(y=y1_trim, sr=16000, n_mfcc=13))
            mfcc2 = StandardScaler().fit_transform(librosa.feature.mfcc(y=y2_trim, sr=16000, n_mfcc=13))
            
            max_len = max(mfcc1.shape[1], mfcc2.shape[1])
            pad = lambda m: np.pad(m, ((0, 0), (0, max_len - m.shape[1])), mode='constant')
            
            cosine_sim = float(cosine_similarity(
                pad(mfcc1).flatten().reshape(1, -1),
                pad(mfcc2).flatten().reshape(1, -1)
            )[0][0] * 100)
            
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
