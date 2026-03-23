#include <stdint.h>

#include "denoise.h"
#include "rnnoise.h"

#if defined(_WIN32)
#define RNNOISE_PYTHON_EXPORT __declspec(dllexport)
#else
#define RNNOISE_PYTHON_EXPORT __attribute__((visibility("default")))
#endif

#define RNNOISE_PYTHON_SAMPLE_RATE 48000
#define RNNOISE_PYTHON_PCM_SCALE 32768.0f

static float rnnoise_python_clip_normalized_float(float sample_value) {
    if (sample_value > 1.0f) {
        return 1.0f;
    }
    if (sample_value < -1.0f) {
        return -1.0f;
    }
    return sample_value;
}

static int16_t rnnoise_python_clip_float_to_int16(float sample_value) {
    if (sample_value > 32767.0f) {
        return 32767;
    }
    if (sample_value < -32768.0f) {
        return -32768;
    }
    if (sample_value >= 0.0f) {
        return (int16_t)(sample_value + 0.5f);
    }
    return (int16_t)(sample_value - 0.5f);
}

RNNOISE_PYTHON_EXPORT DenoiseState *rnnoise_python_create_state(void) {
    return rnnoise_create(NULL);
}

RNNOISE_PYTHON_EXPORT void rnnoise_python_destroy_state(DenoiseState *denoise_state) {
    if (denoise_state != NULL) {
        rnnoise_destroy(denoise_state);
    }
}

RNNOISE_PYTHON_EXPORT int rnnoise_python_get_frame_size(void) {
    return rnnoise_get_frame_size();
}

RNNOISE_PYTHON_EXPORT int rnnoise_python_get_sample_rate(void) {
    return RNNOISE_PYTHON_SAMPLE_RATE;
}

RNNOISE_PYTHON_EXPORT float rnnoise_python_process_frame_float(
    DenoiseState *denoise_state,
    const float *input_frame,
    float *output_frame
) {
    float input_frame_buffer[FRAME_SIZE];
    float output_frame_buffer[FRAME_SIZE];
    int sample_index;
    float speech_probability;

    for (sample_index = 0; sample_index < FRAME_SIZE; ++sample_index) {
        input_frame_buffer[sample_index] =
            rnnoise_python_clip_normalized_float(input_frame[sample_index]) * RNNOISE_PYTHON_PCM_SCALE;
    }

    speech_probability = rnnoise_process_frame(denoise_state, output_frame_buffer, input_frame_buffer);

    for (sample_index = 0; sample_index < FRAME_SIZE; ++sample_index) {
        output_frame[sample_index] =
            rnnoise_python_clip_normalized_float(output_frame_buffer[sample_index] / RNNOISE_PYTHON_PCM_SCALE);
    }

    return speech_probability;
}

RNNOISE_PYTHON_EXPORT float rnnoise_python_process_frame_int16(
    DenoiseState *denoise_state,
    const int16_t *input_frame,
    int16_t *output_frame
) {
    float input_frame_buffer[FRAME_SIZE];
    float output_frame_buffer[FRAME_SIZE];
    int sample_index;
    float speech_probability;

    for (sample_index = 0; sample_index < FRAME_SIZE; ++sample_index) {
        input_frame_buffer[sample_index] = (float)input_frame[sample_index];
    }

    speech_probability = rnnoise_process_frame(denoise_state, output_frame_buffer, input_frame_buffer);

    for (sample_index = 0; sample_index < FRAME_SIZE; ++sample_index) {
        output_frame[sample_index] = rnnoise_python_clip_float_to_int16(output_frame_buffer[sample_index]);
    }

    return speech_probability;
}
