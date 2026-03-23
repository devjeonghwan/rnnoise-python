from __future__ import annotations

import ctypes
from typing import Final

from ._loader import load_native_library


class NativeBindings:
    def __init__(self) -> None:
        self._library = load_native_library()

        self._library.rnnoise_python_create_state.argtypes = []
        self._library.rnnoise_python_create_state.restype = ctypes.c_void_p

        self._library.rnnoise_python_destroy_state.argtypes = [ctypes.c_void_p]
        self._library.rnnoise_python_destroy_state.restype = None

        self._library.rnnoise_python_get_frame_size.argtypes = []
        self._library.rnnoise_python_get_frame_size.restype = ctypes.c_int

        self._library.rnnoise_python_get_sample_rate.argtypes = []
        self._library.rnnoise_python_get_sample_rate.restype = ctypes.c_int

        self._library.rnnoise_python_process_frame_float.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        self._library.rnnoise_python_process_frame_float.restype = ctypes.c_float

        self._library.rnnoise_python_process_frame_int16.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int16),
            ctypes.POINTER(ctypes.c_int16),
        ]
        self._library.rnnoise_python_process_frame_int16.restype = ctypes.c_float

    def create_state(self) -> ctypes.c_void_p:
        state_pointer = self._library.rnnoise_python_create_state()
        if not state_pointer:
            raise RuntimeError("Failed to create an RNNoise denoiser state")
        return state_pointer

    def destroy_state(self, state_pointer: ctypes.c_void_p) -> None:
        self._library.rnnoise_python_destroy_state(state_pointer)

    def get_frame_size(self) -> int:
        return int(self._library.rnnoise_python_get_frame_size())

    def get_sample_rate(self) -> int:
        return int(self._library.rnnoise_python_get_sample_rate())

    def process_float_frame(
            self,
            state_pointer: ctypes.c_void_p,
            input_pointer: ctypes.POINTER(ctypes.c_float),
            output_pointer: ctypes.POINTER(ctypes.c_float),
    ) -> float:
        return float(self._library.rnnoise_python_process_frame_float(state_pointer, input_pointer, output_pointer))

    def process_int16_frame(
            self,
            state_pointer: ctypes.c_void_p,
            input_pointer: ctypes.POINTER(ctypes.c_int16),
            output_pointer: ctypes.POINTER(ctypes.c_int16),
    ) -> float:
        return float(self._library.rnnoise_python_process_frame_int16(state_pointer, input_pointer, output_pointer))


native_bindings: Final = NativeBindings()
FRAME_SIZE: Final[int] = native_bindings.get_frame_size()
SAMPLE_RATE: Final[int] = native_bindings.get_sample_rate()
