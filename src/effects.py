"""
Audio Effects — EE200 Q3A
From-scratch implementations (no librosa needed):
  - add_noise     : additive white Gaussian noise at given SNR
  - pitch_shift   : phase-vocoder pitch-shift  (semitone steps)
  - time_stretch  : phase-vocoder time-stretch  (rate factor)
"""

import numpy as np


# ─── Noise ───────────────────────────────────────────────────────────────────

def add_noise(y: np.ndarray, snr_db: float) -> np.ndarray:
    """
    Add white Gaussian noise at the specified SNR (dB).
    """
    signal_power = np.mean(y ** 2)
    if signal_power == 0:
        return y.copy()
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = np.random.randn(*y.shape) * np.sqrt(noise_power)
    return y + noise


# ─── Phase Vocoder helpers ───────────────────────────────────────────────────

def _phase_vocoder(y: np.ndarray, speed: float,
                   n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """
    Phase-vocoder time-stretch by `speed` (>1 = faster, <1 = slower).
    Pure NumPy/SciPy — no librosa.
    """
    n = len(y)
    if n < n_fft:
        return y.copy()

    window = np.hanning(n_fft)
    # Analysis frames
    n_frames = 1 + (n - n_fft) // hop
    # Analysis STFT
    stft_in = np.zeros((n_fft // 2 + 1, n_frames), dtype=complex)
    for k in range(n_frames):
        start = k * hop
        frame = y[start:start + n_fft] * window
        stft_in[:, k] = np.fft.rfft(frame)

    # Synthesis hop
    hop_syn = hop / speed
    n_out_frames = int(n_frames / speed)
    n_out = int(n_out_frames * hop + n_fft)
    out = np.zeros(n_out)
    win_sum = np.zeros(n_out)

    phase_acc = np.angle(stft_in[:, 0])
    prev_phase = np.angle(stft_in[:, 0])
    freqs = 2 * np.pi * np.arange(n_fft // 2 + 1) / n_fft

    for k in range(n_out_frames):
        # Nearest analysis frame
        ana_k = min(int(k * speed + 0.5), n_frames - 1)
        ana_k_prev = max(ana_k - 1, 0)

        mag = np.abs(stft_in[:, ana_k])
        cur_phase = np.angle(stft_in[:, ana_k])
        prv_phase = np.angle(stft_in[:, ana_k_prev])

        # True phase advance
        dp = cur_phase - prv_phase - freqs * hop
        dp -= 2 * np.pi * np.round(dp / (2 * np.pi))
        inst_freq = freqs + dp / hop

        phase_acc += inst_freq * hop_syn

        frame = np.fft.irfft(mag * np.exp(1j * phase_acc))
        frame *= window

        start = int(k * hop_syn)
        end = start + n_fft
        # Pad output buffer if needed
        if end > len(out):
            out = np.pad(out, (0, end - len(out)))
            win_sum = np.pad(win_sum, (0, end - len(win_sum)))
        out[start:end] += frame
        win_sum[start:end] += window ** 2

    # Normalize
    mask = win_sum > 1e-8
    out[mask] /= win_sum[mask]
    return out.astype(np.float32)


# ─── Public API ─────────────────────────────────────────────────────────────

def time_stretch(y: np.ndarray, rate: float) -> np.ndarray:
    """
    Stretch audio by `rate` (rate > 1 → shorter, rate < 1 → longer).
    E.g. rate=1.1 speeds up by 10 %.
    """
    return _phase_vocoder(y, speed=rate)


def pitch_shift(y: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    """
    Shift pitch by `semitones` half-steps without changing duration.
    Uses time-stretch + resample trick (standard phase-vocoder approach).
    """
    rate = 2 ** (semitones / 12.0)
    # Stretch (changes speed but not pitch)
    y_stretched = _phase_vocoder(y, speed=rate)
    # Resample back to original length to restore duration (shifts pitch)
    orig_len = len(y)
    stretched_len = len(y_stretched)
    if stretched_len == 0:
        return y.copy()
    indices = np.linspace(0, stretched_len - 1, orig_len)
    return np.interp(indices, np.arange(stretched_len), y_stretched).astype(np.float32)
