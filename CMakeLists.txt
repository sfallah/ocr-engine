cmake_minimum_required(VERSION 3.20)
project(ocr_engine LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# model files and reference dumps used by the tests
set(ENG_MODEL_DIR "${CMAKE_SOURCE_DIR}/models" CACHE PATH "directory holding the GGUF files")
set(ENG_GOLDENS "${CMAKE_SOURCE_DIR}/goldens" CACHE PATH "directory holding the reference dumps")

# JPEG decoding has to give the same pixels as PIL in the reference environment, so the decoder is the
# libjpeg-turbo release that environment's Pillow bundles, built here from the unmodified source archive.
include(ExternalProject)
set(JPEG_VERSION 3.1.4.1)
set(JPEG_PREFIX ${CMAKE_BINARY_DIR}/libjpeg-turbo)
ExternalProject_Add(libjpeg_turbo
    URL ${CMAKE_SOURCE_DIR}/third_party/libjpeg-turbo-${JPEG_VERSION}.tar.gz
    URL_HASH SHA256=ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022
    PREFIX ${JPEG_PREFIX}
    CMAKE_ARGS -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=${JPEG_PREFIX} -DCMAKE_INSTALL_LIBDIR=lib
               -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER} -DCMAKE_POSITION_INDEPENDENT_CODE=ON
               -DENABLE_SHARED=OFF -DENABLE_STATIC=ON -DWITH_TURBOJPEG=OFF -DWITH_TOOLS=OFF -DWITH_TESTS=OFF
    BUILD_BYPRODUCTS ${JPEG_PREFIX}/lib/libjpeg.a
)
file(MAKE_DIRECTORY ${JPEG_PREFIX}/include)
add_library(jpeg_pinned STATIC IMPORTED GLOBAL)
set_target_properties(jpeg_pinned PROPERTIES
    IMPORTED_LOCATION ${JPEG_PREFIX}/lib/libjpeg.a
    INTERFACE_INCLUDE_DIRECTORIES ${JPEG_PREFIX}/include)
add_dependencies(jpeg_pinned libjpeg_turbo)

# PNG the same way: Pillow inflates the image data with the zlib-ng its wheel bundles, and the text chunks with Python's
# zlib module. Both releases of the reference environment, built from their unmodified source archives; zlib-ng with
# its own API (zng_*), so the two link side by side.
set(ZLIB_PREFIX ${CMAKE_BINARY_DIR}/zlib)
ExternalProject_Add(zlib_src
    URL ${CMAKE_SOURCE_DIR}/third_party/zlib-1.3.2.tar.gz
    URL_HASH SHA256=bb329a0a2cd0274d05519d61c667c062e06990d72e125ee2dfa8de64f0119d16
    PREFIX ${ZLIB_PREFIX}
    CMAKE_ARGS -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=${ZLIB_PREFIX} -DCMAKE_INSTALL_LIBDIR=lib
               -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER} -DCMAKE_POSITION_INDEPENDENT_CODE=ON
               -DZLIB_BUILD_SHARED=OFF -DZLIB_BUILD_STATIC=ON -DZLIB_BUILD_TESTING=OFF
    BUILD_BYPRODUCTS ${ZLIB_PREFIX}/lib/libz.a
)
file(MAKE_DIRECTORY ${ZLIB_PREFIX}/include)
add_library(zlib_pinned STATIC IMPORTED GLOBAL)
set_target_properties(zlib_pinned PROPERTIES
    IMPORTED_LOCATION ${ZLIB_PREFIX}/lib/libz.a
    INTERFACE_INCLUDE_DIRECTORIES ${ZLIB_PREFIX}/include)
add_dependencies(zlib_pinned zlib_src)

set(ZLIBNG_PREFIX ${CMAKE_BINARY_DIR}/zlib-ng)
ExternalProject_Add(zlibng_src
    URL ${CMAKE_SOURCE_DIR}/third_party/zlib-ng-2.3.3.tar.gz
    URL_HASH SHA256=f9c65aa9c852eb8255b636fd9f07ce1c406f061ec19a2e7d508b318ca0c907d1
    PREFIX ${ZLIBNG_PREFIX}
    CMAKE_ARGS -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=${ZLIBNG_PREFIX} -DCMAKE_INSTALL_LIBDIR=lib
               -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER} -DCMAKE_POSITION_INDEPENDENT_CODE=ON
               -DBUILD_SHARED_LIBS=OFF -DZLIB_COMPAT=OFF -DBUILD_TESTING=OFF -DWITH_GZFILEOP=OFF
    BUILD_BYPRODUCTS ${ZLIBNG_PREFIX}/lib/libz-ng.a
)
file(MAKE_DIRECTORY ${ZLIBNG_PREFIX}/include)
add_library(zlibng_pinned STATIC IMPORTED GLOBAL)
set_target_properties(zlibng_pinned PROPERTIES
    IMPORTED_LOCATION ${ZLIBNG_PREFIX}/lib/libz-ng.a
    INTERFACE_INCLUDE_DIRECTORIES ${ZLIBNG_PREFIX}/include)
add_dependencies(zlibng_pinned zlibng_src)

# Pillow's own C code for PNG pixels, unchanged, built without Python (core/pillow stands in for Python.h and zlib.h)
set(PIL_DIR ${CMAKE_SOURCE_DIR}/third_party/pillow-12.3.0/libImaging)
add_library(pillow_core STATIC core/pillow/pil.c
    ${PIL_DIR}/ZipDecode.c ${PIL_DIR}/Unpack.c ${PIL_DIR}/UnpackYCC.c ${PIL_DIR}/Convert.c ${PIL_DIR}/ConvertYCbCr.c
    ${PIL_DIR}/Copy.c ${PIL_DIR}/Storage.c ${PIL_DIR}/Palette.c ${PIL_DIR}/Mode.c)
target_include_directories(pillow_core PRIVATE core/pillow ${PIL_DIR})
target_compile_definitions(pillow_core PRIVATE HAVE_LIBZ)
target_link_libraries(pillow_core PRIVATE zlibng_pinned)
add_dependencies(pillow_core zlibng_src)

# host code; what runs the model (enc_*, engine) calls backend ops and is built with the backend below
file(GLOB CORE_SRC CONFIGURE_DEPENDS core/*.cpp)
list(FILTER CORE_SRC EXCLUDE REGEX "/core/(enc_|engine|dec\\.)")
add_library(eng_core STATIC ${CORE_SRC})
# the quantizer writes the same file on every machine
set_source_files_properties(core/quant.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-fno-fast-math")
target_include_directories(eng_core PUBLIC core)
target_compile_options(eng_core PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(eng_core PUBLIC jpeg_pinned zlib_pinned pillow_core)
add_dependencies(eng_core libjpeg_turbo zlib_src)

# the GPU backend of this platform
if(APPLE)
    enable_language(OBJCXX)
    file(GLOB METAL_SRC CONFIGURE_DEPENDS backends/metal/*.mm core/enc_*.cpp core/dec.cpp core/engine.cpp)
    add_library(eng_gpu STATIC ${METAL_SRC})
    target_include_directories(eng_gpu PUBLIC core PRIVATE backends/metal)
    target_compile_options(eng_gpu PRIVATE -fobjc-arc -Wall -Wextra)
    # the kernels' source goes into the library; the device's compiler builds it at the first use
    file(GLOB METAL_KERNELS CONFIGURE_DEPENDS backends/metal/kernels/*.metal)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${METAL_KERNELS})
    set(text "")
    foreach(f ${METAL_KERNELS})
        get_filename_component(name ${f} NAME)
        file(READ ${f} src)
        string(APPEND text "{ \"${name}\", R\"metal(${src})metal\" },\n")
    endforeach()
    file(WRITE ${CMAKE_BINARY_DIR}/metal/kernels.inc "${text}")
    target_include_directories(eng_gpu PRIVATE ${CMAKE_BINARY_DIR}/metal)
    target_link_libraries(eng_gpu PUBLIC eng_core "-framework Metal" "-framework Foundation")
else()
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        # the GPU of this machine, unless CMAKE_CUDA_ARCHITECTURES or CUDAARCHS names one; CMake before 3.24 has no
        # "native", so it takes the driver's answer
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
            if(CMAKE_VERSION VERSION_LESS 3.24)
                execute_process(COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
                                OUTPUT_VARIABLE cap OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
                string(REGEX REPLACE "\n.*" "" cap "${cap}")
                string(REPLACE "." "" cap "${cap}")
                if(NOT cap MATCHES "^[0-9]+$")
                    message(FATAL_ERROR "no GPU found: set CMAKE_CUDA_ARCHITECTURES")
                endif()
                set(CMAKE_CUDA_ARCHITECTURES ${cap})
            else()
                set(CMAKE_CUDA_ARCHITECTURES native)
            endif()
        endif()
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        find_package(CUDAToolkit REQUIRED)
        file(GLOB CUDA_SRC CONFIGURE_DEPENDS backends/cuda/*.cu core/enc_*.cpp core/dec.cpp core/engine.cpp)
        add_library(eng_gpu STATIC ${CUDA_SRC})
        target_include_directories(eng_gpu PUBLIC core PRIVATE backends/cuda)
        # the reference regime: IEEE division and square root, no flush to zero
        target_compile_options(eng_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-prec-div=true -prec-sqrt=true -ftz=false>)
        target_link_libraries(eng_gpu PUBLIC eng_core CUDA::cudart)
    endif()
endif()

find_package(Threads REQUIRED)
if(TARGET eng_gpu)
    # single headers as released, checked at every configure
    set(HTTPLIB_DIR ${CMAKE_SOURCE_DIR}/third_party/cpp-httplib-0.66.0)
    set(JSON_DIR ${CMAKE_SOURCE_DIR}/third_party/nlohmann-json-3.12.0)
    foreach(pin "${HTTPLIB_DIR}/httplib.h=51ddd1482c67acb31f3064e48329aade14acc7dd0fab31ee5397193697ea1c35"
                "${JSON_DIR}/json.hpp=aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63")
        string(REGEX REPLACE "=[0-9a-f]+$" "" file "${pin}")
        string(REGEX REPLACE "^.*=" "" want "${pin}")
        file(SHA256 ${file} is)
        if(NOT is STREQUAL want)
            message(FATAL_ERROR "${file} is not the released file: SHA-256 ${is}, expected ${want}")
        endif()
    endforeach()
    add_library(ocr_server STATIC cli/server.cpp)
    target_include_directories(ocr_server PUBLIC cli)
    target_include_directories(ocr_server SYSTEM PRIVATE ${HTTPLIB_DIR} ${JSON_DIR})
    target_compile_options(ocr_server PRIVATE -Wall -Wextra)
    target_link_libraries(ocr_server PUBLIC eng_gpu Threads::Threads)
    add_executable(ocr cli/main.cpp)
    target_link_libraries(ocr PRIVATE ocr_server)
    add_executable(ocr-compare cli/compare.cpp)
    target_link_libraries(ocr-compare PRIVATE eng_gpu)
    target_compile_options(ocr-compare PRIVATE -Wall -Wextra)
    add_executable(ocr-stats cli/stats.cpp)
    target_link_libraries(ocr-stats PRIVATE eng_gpu)
    target_compile_options(ocr-stats PRIVATE -Wall -Wextra)
endif()

add_executable(ocr-quantize cli/quantize.cpp)
target_link_libraries(ocr-quantize PRIVATE eng_core Threads::Threads)
target_compile_options(ocr-quantize PRIVATE -Wall -Wextra)

enable_testing()
file(GLOB TEST_SRC CONFIGURE_DEPENDS tests/test_*.cpp)
if(TARGET eng_gpu)
    file(GLOB GPU_TEST_SRC CONFIGURE_DEPENDS tests/gpu_*.cpp)
    list(APPEND TEST_SRC ${GPU_TEST_SRC})
endif()
foreach(src ${TEST_SRC})
    get_filename_component(name ${src} NAME_WE)
    add_executable(${name} ${src})
    if(TARGET eng_gpu)
        target_link_libraries(${name} PRIVATE eng_gpu)
    else()
        target_link_libraries(${name} PRIVATE eng_core)
    endif()
    target_compile_options(${name} PRIVATE -Wall -Wextra)
    add_test(NAME ${name} COMMAND ${name} ${ENG_MODEL_DIR} ${ENG_GOLDENS})
endforeach()
foreach(t gpu_server gpu_faults)
    if(TARGET ${t})
        target_link_libraries(${t} PRIVATE ocr_server)
        target_include_directories(${t} SYSTEM PRIVATE ${HTTPLIB_DIR} ${JSON_DIR})
    endif()
endforeach()
find_package(Python3 COMPONENTS Interpreter)
if(TARGET eng_gpu AND NOT APPLE AND Python3_Interpreter_FOUND)
    get_filename_component(cuda_bin ${CMAKE_CUDA_COMPILER} DIRECTORY)
    add_test(NAME cuda_pdl_loads COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/tests/cuda_pdl_loads.py ${cuda_bin}/cuobjdump $<TARGET_FILE:ocr>)
    set_tests_properties(cuda_pdl_loads PROPERTIES SKIP_RETURN_CODE 77)
endif()
# these read the files tools/make_quant_files.sh makes; ctest -LE quant leaves them out
set_tests_properties(test_quant_files PROPERTIES LABELS quant)
if(TARGET gpu_quant)
    set_tests_properties(gpu_quant PROPERTIES LABELS quant)
endif()
