cmake_minimum_required(VERSION 3.20)
project(turbosci LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
if(NOT pybind11_DIR)
  execute_process(COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir OUTPUT_VARIABLE pybind11_DIR
                  OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_core csrc/kernels.cpp csrc/image.cpp csrc/lines.cpp csrc/steps.cpp csrc/near.cpp csrc/image_basic.cpp)

# The loops of csrc/image_loops.inl are built for the baseline of the platform,
# and on x86 for SSE4 and AVX2 too; the processor decides when the module loads.
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" TURBOSCI_MACHINE)
if(TURBOSCI_MACHINE MATCHES "^(x86_64|amd64)$")
  target_sources(_core PRIVATE csrc/image_sse4.cpp csrc/image_avx2.cpp)
  target_compile_definitions(_core PRIVATE TURBOSCI_X86)
  if(MSVC)
    set_source_files_properties(csrc/image_avx2.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
  else()
    set_source_files_properties(csrc/image_sse4.cpp PROPERTIES COMPILE_OPTIONS "-msse4.2;-mpopcnt")
    set_source_files_properties(csrc/image_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mpopcnt")
  endif()
endif()

# A build for one processor, such as cortex-a76 (Raspberry Pi 5), cortex-a72
# (Pi 4) or cortex-a53 (Pi 3); see CMakePresets.json. ARM64 has NEON without it.
set(TURBOSCI_CPU "" CACHE STRING "Processor to compile everything for (-mcpu on ARM, -march on x86)")
if(TURBOSCI_CPU AND NOT MSVC)
  if(TURBOSCI_MACHINE MATCHES "^(aarch64|arm64)$")
    target_compile_options(_core PRIVATE -mcpu=${TURBOSCI_CPU})
  else()
    target_compile_options(_core PRIVATE -march=${TURBOSCI_CPU})
  endif()
endif()

if(MSVC)
  target_compile_options(_core PRIVATE /W4 /wd4127)
else()
  # a * b + c rounds twice, as in scipy. Nobody looks at errno or the floating
  # point flags, so that square roots and comparisons run in vectors.
  target_compile_options(_core PRIVATE -Wall -Wextra -ffp-contract=off -fno-math-errno -fno-trapping-math -Wno-psabi)
endif()
install(TARGETS _core DESTINATION turbosci)
