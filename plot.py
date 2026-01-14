from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.image import AxesImage

from models import AudioConfig, FrequencyFrame


class SpectrogramPlot:
    def __init__(self, config: AudioConfig, num_freq_bins: int) -> None:
        self.config = config
        self.frames_per_second = config.sample_rate / config.hop_size
        self.max_frames = int(self.frames_per_second * config.display_seconds)
        self.buffer = np.full((num_freq_bins, self.max_frames), -100.0)
        self.current_frame = 0

        self.fig, self.ax = plt.subplots(figsize=(12, 6))
        self.image: AxesImage = self.ax.imshow(
            self.buffer,
            aspect="auto",
            origin="lower",
            cmap="magma",
            norm=Normalize(vmin=-80, vmax=0),
            extent=[0, config.display_seconds, config.freq_min, config.freq_max],
        )
        self.ax.set_yscale("log")
        self.ax.set_ylabel("Frequency (Hz)")
        self.ax.set_xlabel("Time (s)")
        self.ax.set_title("Real-time Spectrogram")
        self.fig.colorbar(self.image, ax=self.ax, label="Magnitude (dB)")
        plt.ion()
        self.fig.show()

    def update(self, frame: FrequencyFrame) -> None:
        if self.current_frame < self.max_frames:
            self.buffer[:, self.current_frame] = frame.magnitudes_db
            self.current_frame += 1
        else:
            self.buffer = np.roll(self.buffer, -1, axis=1)
            self.buffer[:, -1] = frame.magnitudes_db

        self.image.set_data(self.buffer)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def run(self, frame_generator: Callable[[], list[FrequencyFrame]]) -> None:
        try:
            while plt.fignum_exists(self.fig.number):
                frames = frame_generator()
                for frame in frames:
                    self.update(frame)
                plt.pause(0.001)
        except KeyboardInterrupt:
            pass
        finally:
            plt.close(self.fig)
