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

# host code; what runs the model (enc_*, engine) calls backend ops and is built with the backend below
file(GLOB CORE_SRC CONFIGURE_DEPENDS core/*.cpp)
list(FILTER CORE_SRC EXCLUDE REGEX "/core/(enc_|engine|dec\\.)")
add_library(eng_core STATIC ${CORE_SRC})
target_include_directories(eng_core PUBLIC core third_party)
target_compile_options(eng_core PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(eng_core PUBLIC jpeg_pinned)
add_dependencies(eng_core libjpeg_turbo)

# the GPU backend of this platform
if(APPLE)
    enable_language(OBJCXX)
    file(GLOB METAL_SRC CONFIGURE_DEPENDS backends/metal/*.mm core/enc_*.cpp core/dec.cpp core/engine.cpp)
    add_library(eng_gpu STATIC ${METAL_SRC})
    target_include_directories(eng_gpu PUBLIC core PRIVATE backends/metal)
    target_compile_options(eng_gpu PRIVATE -fobjc-arc -Wall -Wextra)
    target_compile_definitions(eng_gpu PRIVATE ENG_KERNEL_DIR="${CMAKE_SOURCE_DIR}/backends/metal/kernels")
    target_link_libraries(eng_gpu PUBLIC eng_core "-framework Metal" "-framework Foundation")
else()
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 89)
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

if(TARGET eng_gpu)
    add_executable(ocr cli/main.cpp)
    target_link_libraries(ocr PRIVATE eng_gpu)
endif()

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
