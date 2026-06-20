"""
Audio Fingerprinting — EE200 Q3A
Implements:
  - STFT spectrogram
  - Constellation map (local-max peak picking)
  - Paired-hash fingerprinting  (f1, f2, Δt) → hash
  - Single-peak baseline         f1 → hash (for comparison)
  - Database build + query matching via offset histogram
"""

import numpy as np
from scipy.signal import stft
from scipy.ndimage import maximum_filter
from collections import defaultdict


# ─── STFT / Spectrogram ─────────────────────────────────────────────────────

def compute_spectrogram(y: np.ndarray, sr: int,
                        n_fft: int = 2048, hop_length: int = 512
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (freqs, times, log-magnitude spectrogram).
    Uses scipy.signal.stft so no librosa dependency for this step.
    """
    f, t, Zxx = stft(y, fs=sr, nperseg=n_fft, noverlap=n_fft - hop_length,
                     window='hann')
    magnitude = np.abs(Zxx)
    log_mag = np.log1p(magnitude * 1e6)   # log scale, avoid log(0)
    return f, t, log_mag


# ─── Constellation Map ───────────────────────────────────────────────────────

def get_peaks(spectrogram: np.ndarray,
              n_freq_bins: int = 512,
              neighborhood: int = 20,
              threshold_ratio: float = 0.3) -> list[tuple[int, int]]:
    """
    Pick local maxima from the spectrogram (constellation map).
    Uses scipy maximum_filter for fast vectorised computation.
    Works on the lower n_freq_bins frequency bins (musical content).

    Returns list of (time_idx, freq_idx) tuples.
    """
    S = spectrogram[:n_freq_bins, :]
    size = 2 * neighborhood + 1
    local_max = maximum_filter(S, size=(size, size), mode='constant')
    thresh = S.max() * threshold_ratio
    mask = (S == local_max) & (S >= thresh)
    freq_idx, time_idx = np.where(mask)
    return list(zip(time_idx.tolist(), freq_idx.tolist()))


# ─── Paired-Hash Fingerprinting ──────────────────────────────────────────────

def _paired_hashes(peaks: list[tuple[int, int]],
                   fan_out: int = 15,
                   dt_min: int = 1,
                   dt_max: int = 200) -> list[tuple[int, int]]:
    """
    For each anchor peak, pair with the next `fan_out` peaks in the
    target zone [anchor_t + dt_min, anchor_t + dt_max].

    Returns list of (hash_value, time_offset) where:
      hash_value encodes (f1, f2, Δt) as a single integer
      time_offset is anchor_t (used for alignment during matching)
    """
    peaks_sorted = sorted(peaks, key=lambda p: p[0])
    hashes = []
    n = len(peaks_sorted)

    for i, (t1, f1) in enumerate(peaks_sorted):
        count = 0
        for j in range(i + 1, n):
            t2, f2 = peaks_sorted[j]
            dt = t2 - t1
            if dt < dt_min:
                continue
            if dt > dt_max:
                break
            # pack (f1, f2, dt) into one integer
            h = (int(f1) << 20) | (int(f2) << 9) | int(dt & 0x1FF)
            hashes.append((h, t1))
            count += 1
            if count >= fan_out:
                break

    return hashes


def _single_peak_hashes(peaks: list[tuple[int, int]]
                        ) -> list[tuple[int, int]]:
    """
    Baseline: hash is just the frequency bin of each peak.
    Returns list of (hash_value, time_offset).
    """
    return [(int(f), t) for (t, f) in peaks]


# ─── Database ────────────────────────────────────────────────────────────────

def build_db(songs: dict[str, tuple[np.ndarray, int]],
             use_paired: bool = True) -> dict[int, list[tuple[str, int]]]:
    """
    Build fingerprint database.

    songs: {song_name: (audio_array, sample_rate)}
    Returns: {hash_val: [(song_name, time_offset), ...]}
    """
    db = defaultdict(list)
    hash_fn = _paired_hashes if use_paired else _single_peak_hashes

    for name, (y, sr) in songs.items():
        _, _, S = compute_spectrogram(y, sr)
        peaks = get_peaks(S)
        hashes = hash_fn(peaks)
        for h, t in hashes:
            db[h].append((name, t))

    return dict(db)


# ─── Matching ────────────────────────────────────────────────────────────────

def identify(query_audio: np.ndarray, sr: int,
             db: dict[int, list[tuple[str, int]]],
             use_paired: bool = True) -> tuple[str | None, dict]:
    """
    Identify the best matching song for a query clip.

    Returns (best_match_name, scores_dict)
      scores_dict: {song_name: max_offset_bin_count}
    """
    _, _, S = compute_spectrogram(query_audio, sr)
    peaks = get_peaks(S)

    hash_fn = _paired_hashes if use_paired else _single_peak_hashes
    q_hashes = hash_fn(peaks)

    # offset histogram per candidate song
    offsets: dict[str, defaultdict] = defaultdict(lambda: defaultdict(int))

    for h, qt in q_hashes:
        if h not in db:
            continue
        for song_name, dt in db[h]:
            diff = dt - qt           # alignment offset
            offsets[song_name][diff] += 1

    # score = peak of offset histogram
    scores = {}
    for song_name, hist in offsets.items():
        scores[song_name] = max(hist.values())

    if not scores:
        return None, {}

    best = max(scores, key=scores.get)
    return best, scores
