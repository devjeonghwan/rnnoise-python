cmake_minimum_required(VERSION 3.24)
project(rnnoise_python_native LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(rnnoise_submodule_directory "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rnnoise")
set(rnnoise_include_directory "${rnnoise_submodule_directory}/include")
set(rnnoise_source_directory "${rnnoise_submodule_directory}/src")

set(required_rnnoise_files
    "${rnnoise_submodule_directory}/include/rnnoise.h"
    "${rnnoise_source_directory}/denoise.c"
    "${rnnoise_source_directory}/rnnoise_data.c"
    "${rnnoise_source_directory}/rnnoise_data.h"
    "${rnnoise_source_directory}/rnnoise_tables.c"
)

foreach(required_rnnoise_file IN LISTS required_rnnoise_files)
    if(NOT EXISTS "${required_rnnoise_file}")
        message(FATAL_ERROR "Missing RNNoise source file: ${required_rnnoise_file}. Run: python tools/prepare_rnnoise_source_tree.py")
    endif()
endforeach()

add_library(_rnnoise_native SHARED
    src/rnnoise_python/native/rnnoise_python_native.c
    ${rnnoise_source_directory}/celt_lpc.c
    ${rnnoise_source_directory}/denoise.c
    ${rnnoise_source_directory}/kiss_fft.c
    ${rnnoise_source_directory}/nnet.c
    ${rnnoise_source_directory}/nnet_default.c
    ${rnnoise_source_directory}/parse_lpcnet_weights.c
    ${rnnoise_source_directory}/pitch.c
    ${rnnoise_source_directory}/rnn.c
    ${rnnoise_source_directory}/rnnoise_data.c
    ${rnnoise_source_directory}/rnnoise_tables.c
)

target_include_directories(_rnnoise_native PRIVATE
    ${rnnoise_include_directory}
    ${rnnoise_source_directory}
    ${CMAKE_CURRENT_SOURCE_DIR}/src/rnnoise_python/native
)

if(MSVC)
    target_compile_definitions(_rnnoise_native PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

if(NOT WIN32)
    target_link_libraries(_rnnoise_native PRIVATE m)
endif()

set_target_properties(_rnnoise_native PROPERTIES
    PREFIX ""
    OUTPUT_NAME "_rnnoise_native"
)

install(TARGETS _rnnoise_native
    LIBRARY DESTINATION rnnoise_python
    RUNTIME DESTINATION rnnoise_python
)
install(FILES
    ${rnnoise_submodule_directory}/COPYING
    DESTINATION rnnoise_python/licenses
    RENAME COPYING.rnnoise
)
