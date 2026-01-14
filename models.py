from dataclasses import dataclass

import numpy as np


@dataclass
class AudioConfig:
    sample_rate: int = 44100
    chunk_size: int = 1024
    window_size: int = 2048
    hop_size: int = 1024
    display_seconds: int = 30
    freq_min: float = 20.0
    freq_max: float = 20000.0


@dataclass
class FrequencyFrame:
    timestamp: float
    frequencies: np.ndarray
    magnitudes_db: np.ndarray
