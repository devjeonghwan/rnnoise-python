from __future__ import annotations

import ctypes
import platform
from pathlib import Path

_LIBRARY_FILE_NAMES = {
    "Windows": ["_rnnoise_native.dll"],
    "Linux": ["_rnnoise_native.so"],
    "Darwin": ["_rnnoise_native.dylib", "_rnnoise_native.so"],
}


def get_library_path() -> Path:
    system_name = platform.system()
    package_directory = Path(__file__).resolve().parent
    for library_file_name in _LIBRARY_FILE_NAMES.get(system_name, []):
        library_path = package_directory / library_file_name
        if library_path.exists():
            return library_path
    raise FileNotFoundError(f"RNNoise native library was not found for {system_name} in {package_directory}")


def load_native_library() -> ctypes.CDLL:
    return ctypes.CDLL(str(get_library_path()))
