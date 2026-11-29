"""
Simple Voice Clone Classifier
=============================
Extracts understandable acoustic features from speech audio (.wav)
using numpy and soundfile to distinguish Real Human Speech from AI Cloned Speech.
"""

import numpy as np
import soundfile as sf
import io


class SimpleVoiceClassifier:
    """Analyzes speech acoustics for neural vocoder and voice cloning artifacts."""

    def __init__(self):
        pass

    def analyze_audio(self, audio_data, sample_rate: int = 16000) -> dict:
        """
        Analyze audio waveform and extract key acoustic features:
        1. RMS Energy: Overall signal loudness.
        2. Zero-Crossing Rate (ZCR): How rapidly speech crosses zero.
        3. High-Frequency Spectral Ratio: Neural vocoders produce elevated HF energy.
        4. Spectral Centroid: Center of mass of the frequency spectrum.
        """
        # Load audio if bytes/buffer
        if isinstance(audio_data, (bytes, io.BytesIO)):
            if isinstance(audio_data, bytes):
                audio_data = io.BytesIO(audio_data)
            y, sr = sf.read(audio_data)
        else:
            y, sr = audio_data, sample_rate

        # Convert stereo to mono
        if y.ndim > 1:
            y = np.mean(y, axis=1)

        # Normalize amplitude
        max_val = np.max(np.abs(y))
        if max_val > 0:
            y = y / max_val

        # 1. Check for silence
        rms = float(np.sqrt(np.mean(y**2)))
        if rms < 0.008:
            return {
                "label": "SILENCE",
                "is_clone": False,
                "confidence": 0.0,
                "rms_energy": round(rms, 4),
                "zcr": 0.0,
                "hf_ratio": 0.0,
                "message": "Microphone silence or very low audio volume.",
            }

        # 2. Zero-Crossing Rate (ZCR)
        zcr = float(np.mean(np.abs(np.diff(np.sign(y)))) / 2)

        # 3. FFT Frequency Analysis
        fft_vals = np.abs(np.fft.rfft(y))
        freqs = np.fft.rfftfreq(len(y), 1.0 / sr)

        # Spectral Centroid (Center of frequency energy)
        sum_fft = np.sum(fft_vals) + 1e-9
        spectral_centroid = float(np.sum(freqs * fft_vals) / sum_fft)

        # High-Frequency Energy Ratio (> 5000 Hz)
        # Raised threshold: browser mic recordings naturally have more HF content.
        # AI vocoders produce a distinctive unnatural peak ABOVE 5 kHz.
        hf_mask = freqs > 5000
        hf_energy = np.sum(fft_vals[hf_mask]) / sum_fft

        # Also check the mid-high band (3–5 kHz) for vocoder buzz
        mid_hf_mask = (freqs > 3000) & (freqs <= 5000)
        mid_hf_energy = np.sum(fft_vals[mid_hf_mask]) / sum_fft

        # Spectral flatness: human voice is tonal (low flatness); vocoders are noisy (high)
        log_mean = np.exp(np.mean(np.log(fft_vals + 1e-9)))
        arith_mean = np.mean(fft_vals) + 1e-9
        spectral_flatness = float(log_mean / arith_mean)  # 0=tonal, 1=noise-like

        # 4. Classification Decision
        # Human voice recorded via browser mic:
        #   ZCR ~ 0.08–0.14, HF(>5kHz) ~ 0.15–0.28, centroid ~ 1500–2500 Hz
        # AI-cloned (neural vocoder):
        #   ZCR > 0.18, HF(>5kHz) > 0.35, centroid > 3000 Hz, high flatness
        clone_score = 0.0

        # High-frequency energy above 5 kHz — vocoders leave unnatural HF artifacts
        if hf_energy > 0.38:
            clone_score += 0.45   # strong vocoder HF signature
        elif hf_energy > 0.28:
            clone_score += 0.35   # moderate — could be real or cloned
        elif hf_energy > 0.18:
            clone_score += 0.08   # mild — probably real mic noise

        # ZCR — human conversational speech is 0.06–0.16
        if zcr > 0.20:
            clone_score += 0.35   # very high — vocoder-like
        elif zcr > 0.16:
            clone_score += 0.15   # elevated but borderline
        elif zcr > 0.12:
            clone_score += 0.05   # normal upper range for real speech

        # Spectral centroid — real speech centers below 2800 Hz
        if spectral_centroid > 3000:
            clone_score += 0.30
        elif spectral_centroid > 2800:
            clone_score += 0.08

        # Spectral flatness — vocoders sound noisier
        if spectral_flatness > 0.25:
            clone_score += 0.10

        # Bound probability between 5% and 95%
        clone_prob = min(0.95, max(0.05, clone_score))
        is_clone = clone_prob >= 0.55   # slightly higher bar to call "cloned"

        return {
            "label": "AI CLONED (SYNTHETIC)" if is_clone else "GENUINE HUMAN SPEECH",
            "is_clone": is_clone,
            "synthetic_probability": round(clone_prob * 100, 1),
            "genuine_probability": round((1.0 - clone_prob) * 100, 1),
            "rms_energy": round(rms, 4),
            "zcr": round(zcr, 4),
            "spectral_centroid_hz": round(spectral_centroid, 1),
            "high_freq_ratio": round(float(hf_energy), 3),
            "duration_sec": round(len(y) / sr, 2),
        }

