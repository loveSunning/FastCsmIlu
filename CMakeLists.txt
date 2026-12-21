cmake_minimum_required(VERSION 3.25)
if(FASTCSMILU_BUILD STREQUAL "corex")
  include(cmake/CoreX.cmake)
elseif(NOT FASTCSMILU_BUILD STREQUAL "cuda")
  message(FATAL_ERROR "Use FASTCSMILU_BUILD=corex or cuda via setup.py")
endif()
project(FastCsmIlu LANGUAGES CXX CUDA)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
add_library(_C MODULE csrc/bindings/normalization.cpp csrc/normalization/rms_norm.cu)
target_include_directories(_C PRIVATE include "${TORCH_ROOT}/include"
  "${TORCH_ROOT}/include/torch/csrc/api/include")
target_link_libraries(_C PRIVATE Python::Module)
foreach(lib IN ITEMS c10 torch torch_cpu c10_cuda torch_cuda)
  find_library(${lib}_path NAMES ${lib} PATHS "${TORCH_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
  target_link_libraries(_C PRIVATE "${${lib}_path}")
endforeach()
target_compile_definitions(_C PRIVATE _GLIBCXX_USE_CXX11_ABI=${TORCH_ABI})
if(FASTCSMILU_BUILD STREQUAL "corex")
  target_include_directories(_C PRIVATE "${COREX_ROOT}/include")
  target_compile_options(_C PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-x;ivcore;-O3>")
  # CoreX PyTorch selects its C10 ABI via __ILUVATAR__. Plain C++ bindings
  # don't inherit the macro from clang's -x ivcore device compilation.
  target_compile_definitions(_C PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:__ILUVATAR__>
    FASTCSMILU_ARCH="${CMAKE_CUDA_ARCHITECTURES}")
else()
  target_include_directories(_C PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_compile_definitions(_C PRIVATE FASTCSMILU_ARCH="cuda")
endif()
if(MSVC)
  target_compile_options(_C PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/bigobj;/permissive-;/Zc:__cplusplus>")
  target_compile_definitions(_C PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  # The PyTorch module uses the dynamic MSVC runtime, including with static cudart.
  target_link_options(_C PRIVATE /NODEFAULTLIB:LIBCMT)
endif()
get_filename_component(out_dir "${EXTENSION_PATH}" DIRECTORY)
get_filename_component(out_name "${EXTENSION_PATH}" NAME)
set_target_properties(_C PROPERTIES
  CXX_STANDARD 20 CUDA_STANDARD 20 CXX_STANDARD_REQUIRED YES CUDA_STANDARD_REQUIRED YES
  PREFIX "" OUTPUT_NAME "${out_name}" SUFFIX ""
  LIBRARY_OUTPUT_DIRECTORY "${out_dir}" LIBRARY_OUTPUT_DIRECTORY_RELEASE "${out_dir}"
  BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "$ORIGIN/../torch/lib")
