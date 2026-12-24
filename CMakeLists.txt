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

pybind11_add_module(_core csrc/kernels.cpp)
if(MSVC)
  target_compile_options(_core PRIVATE /W4 /wd4127)
else()
  # a * b + c rounds twice, as in scipy. Nobody looks at errno or the floating
  # point flags, so that square roots and comparisons run in vectors.
  target_compile_options(_core PRIVATE -Wall -Wextra -ffp-contract=off -fno-math-errno -fno-trapping-math)
endif()
install(TARGETS _core DESTINATION turbosci)
