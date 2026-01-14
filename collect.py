from contextlib import contextmanager
from typing import Iterator

import numpy as np
import sounddevice as sd

from models import AudioConfig


@contextmanager
def create_audio_stream(config: AudioConfig) -> Iterator[sd.InputStream]:
    stream = sd.InputStream(
        samplerate=config.sample_rate,
        channels=1,
        dtype=np.float32,
        blocksize=config.chunk_size,
    )
    stream.start()
    try:
        yield stream
    finally:
        stream.stop()
        stream.close()


def read_chunk(stream: sd.InputStream, chunk_size: int) -> np.ndarray:
    data, _ = stream.read(chunk_size)
    return data.flatten()
