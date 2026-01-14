import time

import numpy as np

from models import AudioConfig, FrequencyFrame


class AudioProcessor:
    def __init__(self, config: AudioConfig) -> None:
        self.config = config
        self.buffer = np.array([], dtype=np.float32)
        self.window = np.hanning(config.window_size)
        self.frequencies = np.fft.rfftfreq(config.window_size, 1.0 / config.sample_rate)
        self.freq_mask = (self.frequencies >= config.freq_min) & (self.frequencies <= config.freq_max)
        self.filtered_frequencies = self.frequencies[self.freq_mask]

    def push_samples(self, samples: np.ndarray) -> list[FrequencyFrame]:
        self.buffer = np.concatenate([self.buffer, samples])
        frames = []

        while len(self.buffer) >= self.config.window_size:
            windowed = self.buffer[: self.config.window_size] * self.window
            frame = self._compute_frame(windowed)
            frames.append(frame)
            self.buffer = self.buffer[self.config.hop_size :]

        return frames

    def _compute_frame(self, windowed: np.ndarray) -> FrequencyFrame:
        spectrum = np.fft.rfft(windowed)
        magnitudes = np.abs(spectrum)
        magnitudes_db = 20 * np.log10(magnitudes + 1e-10)
        filtered_magnitudes_db = magnitudes_db[self.freq_mask]

        return FrequencyFrame(
            timestamp=time.time(),
            frequencies=self.filtered_frequencies.copy(),
            magnitudes_db=filtered_magnitudes_db,
        )
