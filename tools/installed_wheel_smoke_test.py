from __future__ import annotations

import array

from rnnoise_python import FRAME_SIZE, SAMPLE_RATE, RnnoiseDenoiser


def main() -> None:
    with RnnoiseDenoiser() as denoiser:
        assert FRAME_SIZE == 480
        assert SAMPLE_RATE == 48000
        assert denoiser.frame_size == FRAME_SIZE
        assert denoiser.sample_rate == SAMPLE_RATE

        integer_input_frame = array.array("h", [0] * denoiser.frame_size)
        integer_processed_frame = denoiser.process_int16_frame(integer_input_frame)
        assert len(integer_processed_frame.samples) == denoiser.frame_size
        assert isinstance(integer_processed_frame.speech_probability, float)

        floating_input_frame = array.array("f", [0.0] * denoiser.frame_size)
        floating_processed_frame = denoiser.process_float32_frame(floating_input_frame)
        assert len(floating_processed_frame.samples) == denoiser.frame_size
        assert isinstance(floating_processed_frame.speech_probability, float)

        denoiser.reset()

        processed_frames = list(
            denoiser.process_frames(
                [
                    array.array("h", [0] * denoiser.frame_size),
                    array.array("h", [0] * denoiser.frame_size),
                ]
            )
        )
        assert len(processed_frames) == 2
        assert all(len(processed_frame.samples) == denoiser.frame_size for processed_frame in processed_frames)


if __name__ == "__main__":
    main()
