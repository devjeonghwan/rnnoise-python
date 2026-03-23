from __future__ import annotations

import array
import ctypes
from dataclasses import dataclass
from typing import Any, Iterable, Iterator

from ._binding import FRAME_SIZE, SAMPLE_RATE, native_bindings

try:
    import numpy
except ImportError:
    numpy = None

_INT16_FORMAT_CODES = {"h"}
_FLOAT32_FORMAT_CODES = {"f"}


@dataclass(frozen=True)
class ProcessedFrame:
    samples: Any
    speech_probability: float


class RnnoiseDenoiser:
    frame_size = FRAME_SIZE
    sample_rate = SAMPLE_RATE

    def __init__(self) -> None:
        self._state_pointer = native_bindings.create_state()
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            native_bindings.destroy_state(self._state_pointer)
            self._closed = True

    def reset(self) -> None:
        self.close()
        self._state_pointer = native_bindings.create_state()
        self._closed = False

    def process_frame(self, input_frame: Any) -> ProcessedFrame:
        self._ensure_open()
        input_view = self._get_memory_view(input_frame)
        format_code = self._get_supported_format_code(input_view)
        output_frame = self._allocate_output_frame(input_frame, format_code)
        output_view = memoryview(output_frame)

        if format_code in _INT16_FORMAT_CODES:
            speech_probability = native_bindings.process_int16_frame(
                self._state_pointer,
                self._get_int16_pointer(input_view),
                self._get_int16_pointer(output_view),
            )
        else:
            speech_probability = native_bindings.process_float_frame(
                self._state_pointer,
                self._get_float_pointer(input_view),
                self._get_float_pointer(output_view),
            )

        return ProcessedFrame(samples=output_frame, speech_probability=speech_probability)

    def process_frames(self, input_frames: Iterable[Any]) -> Iterator[ProcessedFrame]:
        for input_frame in input_frames:
            yield self.process_frame(input_frame)

    def __enter__(self) -> "RnnoiseDenoiser":
        return self

    def __exit__(self, exception_type: object, exception_value: object, traceback: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("The RNNoise denoiser has already been closed")

    def _get_memory_view(self, input_frame: Any) -> memoryview:
        try:
            input_view = memoryview(input_frame)
        except TypeError as error:
            raise TypeError(
                "input_frame must expose a one-dimensional writable buffer such as array.array or numpy.ndarray"
            ) from error

        if input_view.ndim != 1:
            raise ValueError("input_frame must be one-dimensional")
        if not input_view.c_contiguous:
            raise ValueError("input_frame must be C-contiguous")
        if input_view.readonly:
            raise TypeError("input_frame must be writable")
        if len(input_view) != FRAME_SIZE:
            raise ValueError(f"input_frame must contain exactly {FRAME_SIZE} samples")
        return input_view

    def _get_supported_format_code(self, input_view: memoryview) -> str:
        format_code = input_view.format.lstrip("@=<>!")
        if input_view.itemsize == 2 and format_code in _INT16_FORMAT_CODES:
            return "h"
        if input_view.itemsize == 4 and format_code in _FLOAT32_FORMAT_CODES:
            return "f"
        raise TypeError("input_frame must contain int16 or float32 samples")

    def _allocate_output_frame(self, input_frame: Any, format_code: str) -> Any:
        if numpy is not None and isinstance(input_frame, numpy.ndarray):
            return numpy.empty_like(input_frame)
        if format_code == "h":
            return array.array("h", [0]) * FRAME_SIZE
        return array.array("f", [0.0]) * FRAME_SIZE

    def _get_int16_pointer(self, input_view: memoryview) -> ctypes.POINTER(ctypes.c_int16):
        byte_view = input_view.cast("B")
        byte_array = (ctypes.c_ubyte * byte_view.nbytes).from_buffer(byte_view)
        return ctypes.cast(ctypes.addressof(byte_array), ctypes.POINTER(ctypes.c_int16))

    def _get_float_pointer(self, input_view: memoryview) -> ctypes.POINTER(ctypes.c_float):
        byte_view = input_view.cast("B")
        byte_array = (ctypes.c_ubyte * byte_view.nbytes).from_buffer(byte_view)
        return ctypes.cast(ctypes.addressof(byte_array), ctypes.POINTER(ctypes.c_float))
