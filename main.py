from collect import create_audio_stream, read_chunk
from models import AudioConfig
from plot import SpectrogramPlot
from process import AudioProcessor


def main() -> None:
    config = AudioConfig()
    processor = AudioProcessor(config)
    plot = SpectrogramPlot(config, num_freq_bins=len(processor.filtered_frequencies))

    with create_audio_stream(config) as stream:
        def get_frames() -> list:
            samples = read_chunk(stream, config.chunk_size)
            return processor.push_samples(samples)

        plot.run(get_frames)


if __name__ == "__main__":
    main()
