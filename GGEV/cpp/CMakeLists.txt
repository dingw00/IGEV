cmake_minimum_required(VERSION 3.18)
project(ggev_onnx_inference LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ONNXRUNTIME_ROOT "" CACHE PATH "Path to an ONNX Runtime C/C++ release")
option(GGEV_COPY_RUNTIME_DLLS "Copy Windows runtime DLLs beside the executable" ON)
if(NOT ONNXRUNTIME_ROOT)
  message(FATAL_ERROR "Set ONNXRUNTIME_ROOT to the extracted ONNX Runtime directory")
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  PATHS "${ONNXRUNTIME_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime
  PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)

add_executable(ggev_onnx main.cpp)
target_include_directories(ggev_onnx PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(ggev_onnx PRIVATE "${ONNXRUNTIME_LIBRARY}" ${OpenCV_LIBS})

if(MSVC)
  target_compile_options(ggev_onnx PRIVATE /W4 /utf-8)
else()
  target_compile_options(ggev_onnx PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(WIN32 AND GGEV_COPY_RUNTIME_DLLS)
  set(ORT_DLLS)
  foreach(DLL_NAME onnxruntime.dll onnxruntime_providers_shared.dll
                   onnxruntime_providers_cuda.dll)
    if(EXISTS "${ONNXRUNTIME_ROOT}/lib/${DLL_NAME}")
      list(APPEND ORT_DLLS "${ONNXRUNTIME_ROOT}/lib/${DLL_NAME}")
    endif()
  endforeach()
  get_filename_component(OPENCV_BIN_DIR "${OpenCV_DIR}/../bin" ABSOLUTE)
  file(GLOB OPENCV_DLLS "${OPENCV_BIN_DIR}/opencv_world*.dll")
  list(FILTER OPENCV_DLLS EXCLUDE REGEX "d\\.dll$")
  add_custom_command(TARGET ggev_onnx POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${ORT_DLLS} ${OPENCV_DLLS} $<TARGET_FILE_DIR:ggev_onnx>
    COMMAND_EXPAND_LISTS)
elseif(UNIX)
  set_target_properties(ggev_onnx PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib"
    INSTALL_RPATH "$ORIGIN")
endif()
