"""
Audio Utilities — EE200 Q3A
Load any audio format to mono float32 numpy array via librosa/ffmpeg.
"""

import numpy as np
import librosa


def load_audio(path: str, sr: int = 22050, mono: bool = True
               ) -> tuple[np.ndarray, int]:
    """
    Load an audio file (mp3, wav, flac, …) and return (y, sr).
    y  : float32 numpy array in range [-1, 1]
    sr : sample rate (default 22050)
    """
    y, sr_out = librosa.load(path, sr=sr, mono=mono)
    return y.astype(np.float32), int(sr_out)


def clip(y: np.ndarray, sr: int,
         start_sec: float, duration_sec: float) -> np.ndarray:
    """Extract a clip from a loaded audio array."""
    s = int(start_sec * sr)
    e = s + int(duration_sec * sr)
    return y[s:e]
