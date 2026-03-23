# rnnoise-python

Python bindings for RNNoise.

## Scope

The current API supports only

- 48 kHz mono audio
- 480-sample frames

### Public constants

- `FRAME_SIZE == 480`
- `SAMPLE_RATE == 48000`

### Public methods

- `process_int16_frame()` expects an `int16` PCM frame
- `process_float32_frame()` expects a normalized `float32` frame in `[-1.0, 1.0]`
- `process_frame()` dispatches based on the input dtype
- `process_frames()` processes an iterable of frames

NumPy is optional. The core API works without NumPy as long as the input exposes a one-dimensional buffer.

## Usage

### `int16` PCM frame

```python
import array

from rnnoise_python import FRAME_SIZE, RnnoiseDenoiser

input_frame = array.array("h", [0] * FRAME_SIZE)

with RnnoiseDenoiser() as denoiser:
    processed_frame = denoiser.process_int16_frame(input_frame)

output_frame = processed_frame.samples
speech_probability = processed_frame.speech_probability
```

### Normalized `float32` frame

```python
import array

from rnnoise_python import FRAME_SIZE, RnnoiseDenoiser

input_frame = array.array("f", [0.0] * FRAME_SIZE)

with RnnoiseDenoiser() as denoiser:
    processed_frame = denoiser.process_float32_frame(input_frame)

output_frame = processed_frame.samples
speech_probability = processed_frame.speech_probability
```

### NumPy input

```python
import numpy

from rnnoise_python import FRAME_SIZE, RnnoiseDenoiser

input_frame = numpy.zeros(FRAME_SIZE, dtype=numpy.float32)

with RnnoiseDenoiser() as denoiser:
    processed_frame = denoiser.process_frame(input_frame)

output_frame = processed_frame.samples
speech_probability = processed_frame.speech_probability
```

### Multiple frames

```python
import array

from rnnoise_python import FRAME_SIZE, RnnoiseDenoiser

input_frames = [
    array.array("h", [0] * FRAME_SIZE),
    array.array("h", [0] * FRAME_SIZE),
]

with RnnoiseDenoiser() as denoiser:
    for processed_frame in denoiser.process_frames(input_frames):
        output_frame = processed_frame.samples
        speech_probability = processed_frame.speech_probability
```

## Notes

- Input must be one-dimensional.
- Frame length must be exactly 480 samples.
- Stereo and arbitrary sample rates are not supported yet.
- File I/O, streaming helpers, and resampling are not included yet.

## Local build

```powershell
git submodule update --init --recursive
python tools/prepare_rnnoise_source_tree.py
python -m pip wheel . -w dist
```
