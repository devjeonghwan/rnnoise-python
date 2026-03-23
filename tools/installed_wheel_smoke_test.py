from __future__ import annotations

import array

from rnnoise_python import RnnoiseDenoiser


def main() -> None:
    with RnnoiseDenoiser() as denoiser:
        assert denoiser.frame_size == 480
        assert denoiser.sample_rate == 48000

        integer_input_frame = array.array("h", [0] * denoiser.frame_size)
        integer_processed_frame = denoiser.process_frame(integer_input_frame)
        assert len(integer_processed_frame.samples) == denoiser.frame_size
        assert isinstance(integer_processed_frame.speech_probability, float)

        floating_input_frame = array.array("f", [0.0] * denoiser.frame_size)
        floating_processed_frame = denoiser.process_frame(floating_input_frame)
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
