from __future__ import annotations

import array
import math

import numpy
import pytest

import rnnoise_python


def create_int16_input_frame(sample_value: int = 0) -> array.array:
    return array.array("h", [sample_value] * rnnoise_python.FRAME_SIZE)


def create_float32_input_frame(sample_value: float = 0.0) -> array.array:
    return array.array("f", [sample_value] * rnnoise_python.FRAME_SIZE)


def test_public_constants_are_exported() -> None:
    assert rnnoise_python.FRAME_SIZE == 480
    assert rnnoise_python.SAMPLE_RATE == 48000


def test_process_int16_frame_returns_int16_samples() -> None:
    with rnnoise_python.RnnoiseDenoiser() as denoiser:
        processed_frame = denoiser.process_int16_frame(create_int16_input_frame())

    assert isinstance(processed_frame.samples, array.array)
    assert processed_frame.samples.typecode == "h"
    assert len(processed_frame.samples) == rnnoise_python.FRAME_SIZE
    assert 0.0 <= processed_frame.speech_probability <= 1.0


def test_process_float32_frame_returns_normalized_float32_samples() -> None:
    with rnnoise_python.RnnoiseDenoiser() as denoiser:
        processed_frame = denoiser.process_float32_frame(create_float32_input_frame(2.0))

    assert isinstance(processed_frame.samples, array.array)
    assert processed_frame.samples.typecode == "f"
    assert len(processed_frame.samples) == rnnoise_python.FRAME_SIZE
    assert 0.0 <= processed_frame.speech_probability <= 1.0
    assert max(abs(sample_value) for sample_value in processed_frame.samples) <= 1.0


def test_process_frame_dispatches_by_input_dtype() -> None:
    with rnnoise_python.RnnoiseDenoiser() as denoiser:
        integer_processed_frame = denoiser.process_frame(create_int16_input_frame())
        floating_processed_frame = denoiser.process_frame(create_float32_input_frame())

    assert integer_processed_frame.samples.typecode == "h"
    assert floating_processed_frame.samples.typecode == "f"


def test_readonly_memoryview_input_is_supported() -> None:
    readonly_input_frame = memoryview(create_int16_input_frame()).toreadonly()

    with rnnoise_python.RnnoiseDenoiser() as denoiser:
        processed_frame = denoiser.process_int16_frame(readonly_input_frame)

    assert processed_frame.samples.typecode == "h"
    assert len(processed_frame.samples) == rnnoise_python.FRAME_SIZE


def test_non_contiguous_numpy_input_is_supported() -> None:
    non_contiguous_input_frame = numpy.zeros(rnnoise_python.FRAME_SIZE * 2, dtype=numpy.float32)[::2]
    assert not non_contiguous_input_frame.flags.c_contiguous

    with rnnoise_python.RnnoiseDenoiser() as denoiser:
        processed_frame = denoiser.process_float32_frame(non_contiguous_input_frame)

    assert isinstance(processed_frame.samples, numpy.ndarray)
    assert processed_frame.samples.dtype == numpy.float32
    assert processed_frame.samples.shape == non_contiguous_input_frame.shape
    assert processed_frame.samples.flags.c_contiguous


def test_invalid_frame_length_raises_value_error() -> None:
    with rnnoise_python.RnnoiseDenoiser() as denoiser:
        with pytest.raises(ValueError, match="exactly 480 samples"):
            denoiser.process_int16_frame(array.array("h", [0] * 479))


def test_invalid_sample_type_raises_type_error() -> None:
    invalid_input_frame = array.array("i", [0] * rnnoise_python.FRAME_SIZE)

    with rnnoise_python.RnnoiseDenoiser() as denoiser:
        with pytest.raises(TypeError, match="int16 or float32 samples"):
            denoiser.process_frame(invalid_input_frame)


def test_explicit_method_rejects_wrong_dtype() -> None:
    with rnnoise_python.RnnoiseDenoiser() as denoiser:
        with pytest.raises(TypeError, match="float32 samples"):
            denoiser.process_float32_frame(create_int16_input_frame())


def test_closed_denoiser_rejects_processing() -> None:
    denoiser = rnnoise_python.RnnoiseDenoiser()
    denoiser.close()

    with pytest.raises(RuntimeError, match="already been closed"):
        denoiser.process_int16_frame(create_int16_input_frame())


def test_reset_restores_processing() -> None:
    denoiser = rnnoise_python.RnnoiseDenoiser()
    denoiser.close()
    denoiser.reset()
    processed_frame = denoiser.process_int16_frame(create_int16_input_frame())
    denoiser.close()

    assert len(processed_frame.samples) == rnnoise_python.FRAME_SIZE


def test_process_frames_yields_one_result_per_frame() -> None:
    input_frames = [
        create_int16_input_frame(),
        create_int16_input_frame(),
        create_int16_input_frame(),
    ]

    with rnnoise_python.RnnoiseDenoiser() as denoiser:
        processed_frames = list(denoiser.process_frames(input_frames))

    assert len(processed_frames) == 3
    assert all(len(processed_frame.samples) == rnnoise_python.FRAME_SIZE for processed_frame in processed_frames)
    assert all(math.isfinite(processed_frame.speech_probability) for processed_frame in processed_frames)
