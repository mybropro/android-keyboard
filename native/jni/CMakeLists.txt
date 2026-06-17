cmake_minimum_required(VERSION 3.22)
project(latinime)

# ------------------------------------------------------------------
# Build options
# ------------------------------------------------------------------
option(EXT_BUILD        "External build" OFF)
option(EXT_BUILD_ASAN   "External build with ASAN" OFF)
option(FLAG_DBG         "Enable debug build" OFF)
option(FLAG_DO_PROFILE  "Enable profiling build" OFF)

# Compile the ggml quantized matmul kernels (ggml-quants.c) with ARMv8.2-A
# dotprod (SDOT/UDOT). Those kernels already contain vdotq_s32 paths guarded by
# __ARM_FEATURE_DOTPROD; this flag is what makes that macro defined so the
# faster int8 dot-product code is actually compiled in, speeding up whisper
# transcription on capable cores.
#
# DANGER: this vendored ggml fork has NO runtime CPU feature detection. There is
# no getauxval/HWCAP probing anywhere in native/, and every ggml_cpu_has_* is a
# compile-time constant, so the kernel variant is chosen purely by preprocessor.
# Enabling this therefore emits dotprod instructions unconditionally, which will
# SIGILL on the ARMv8.0 devices we still ship to. Leave OFF for shipping builds.
# It exists so a maintainer can produce a benchmark build targeting ARMv8.2+
# hardware only. Shipping it on-by-default requires real runtime dispatch or a
# raised minimum architecture first.
option(GGML_ARM_DOTPROD "Compile ggml-quants.c with ARMv8.2-A dotprod (arm64 only; UNSAFE by default: no runtime guard, SIGILLs on ARMv8.0)" OFF)


# ------------------------------------------------------------------
# Global build settings
# ------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_ANDROID_STL_TYPE c++_static)

# We always use optimization because GGML would otherwise run at an unusable speed
set(CMAKE_C_FLAGS_RELEASE   "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

if(EXT_BUILD)
    set(CMAKE_C_FLAGS_DEBUG   "-O0 -ggdb")
    set(CMAKE_CXX_FLAGS_DEBUG "-O0 -ggdb")
    find_package(JNI REQUIRED)
else()
    set(CMAKE_C_FLAGS_DEBUG   "-O1 -ggdb")
    set(CMAKE_CXX_FLAGS_DEBUG "-O1 -ggdb")
endif()

add_compile_options(
        -Wall -Wextra -Weffc++ -Wformat=2 -Wcast-qual -Wcast-align
        -Wwrite-strings -Wfloat-equal -Wpointer-arith -Winit-self
        -Wredundant-decls -Woverloaded-virtual -Wsign-promo
        -Wno-system-headers -Wno-deprecated-copy
        -Wno-unused-parameter -Wno-unused-function
        -Wno-vla-cxx-extension
        -fexceptions
        -DHAVE_PTHREAD
)

if(EXT_BUILD_ASAN)
    add_compile_options(-fsanitize=address)
    add_link_options(-fsanitize=address)
endif()

# Enable NEON unconditionally (same as LOCAL_ARM_NEON := true)
if(${ANDROID_ABI} MATCHES "armeabi-v7a")
    add_compile_options(-mfpu=neon)
endif()

# Optionally compile only the ggml quant kernels with ARMv8.2-A dotprod on
# arm64. Scoped to ggml-quants.c (the sole translation unit containing the
# vdotq_s32 paths) via set_source_files_properties so the rest of the target
# stays at the project baseline arch. OFF by default -- see GGML_ARM_DOTPROD
# above for why this must not ship on-by-default without runtime dispatch.
if(GGML_ARM_DOTPROD AND ${ANDROID_ABI} MATCHES "arm64-v8a")
    message(WARNING
        "GGML_ARM_DOTPROD is ON: ggml-quants.c will be built with "
        "-march=armv8.2-a+dotprod. This has NO runtime guard and will crash "
        "(SIGILL) on ARMv8.0 devices. Use for benchmark builds only.")
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/src/ggml/ggml-quants.c
        PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod")
endif()

# ------------------------------------------------------------------
# Source files
# ------------------------------------------------------------------
include(${CMAKE_CURRENT_SOURCE_DIR}/NativeFileList.cmake)

# ------------------------------------------------------------------
# Static library: libjni_latinime_common_static
# ------------------------------------------------------------------
add_library(jni_latinime_common_static STATIC ${LATIN_IME_CORE_SRC_FILES})

target_include_directories(jni_latinime_common_static PRIVATE ${LATIN_IME_CORE_INCLUDE})
if(EXT_BUILD)
    target_include_directories(jni_latinime_common_static PRIVATE ${JNI_INCLUDE_DIRS})
endif()

if(FLAG_DO_PROFILE)
    message(STATUS "Making profiling version of native library")
    target_compile_definitions(jni_latinime_common_static PRIVATE FLAG_DO_PROFILE)
    target_compile_options(jni_latinime_common_static PRIVATE -funwind-tables)
elseif(FLAG_DBG)
    message(STATUS "Making debug version of native library")
    target_compile_definitions(jni_latinime_common_static PRIVATE FLAG_DBG)
endif()

# ------------------------------------------------------------------
# Shared library: libjni_latinime.so
# ------------------------------------------------------------------
if(NOT EXT_BUILD)
    add_library(jni_latinime SHARED ${LATIN_IME_JNI_SRC_FILES})

    target_include_directories(jni_latinime PRIVATE ${LATIN_IME_JNI_INCLUDE})

    target_link_libraries(jni_latinime
            jni_latinime_common_static
            log
            dl)
endif()