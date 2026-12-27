cmake_minimum_required(VERSION 3.23)
project(gpu_easygraph LANGUAGES CXX CUDA)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

file(GLOB SOURCES CONFIGURE_DEPENDS
    functions/*/*.cpp
    functions/*/*.cu
    common/*.cpp
    common/*.cu
    runtime/*.cpp
    runtime/*.cu
)

find_package(CUDAToolkit REQUIRED)
add_library(gpu_easygraph OBJECT ${SOURCES})
target_link_libraries(gpu_easygraph PRIVATE CUDA::cudart CUDA::cusparse)
# Conda CUDA 13 packages CCCL under include/cccl; toolkit installations may
# already provide thrust/cub directly in include. Accept both layouts.
find_path(EGMGPU_CCCL_INCLUDE_DIR thrust/version.h
    HINTS ${CUDAToolkit_INCLUDE_DIRS}
    PATH_SUFFIXES cccl)
if (EGMGPU_CCCL_INCLUDE_DIR)
    target_include_directories(gpu_easygraph PRIVATE ${EGMGPU_CCCL_INCLUDE_DIR})
    target_include_directories(cpp_easygraph PRIVATE ${EGMGPU_CCCL_INCLUDE_DIR})
endif()

target_include_directories(gpu_easygraph
    PRIVATE common
    PRIVATE functions
    PRIVATE runtime
)

if (EGMGPU_ENABLE_NCCL)
    target_compile_definitions(gpu_easygraph PRIVATE EGMGPU_HAS_NCCL=1)
    target_link_libraries(gpu_easygraph PRIVATE EGMGPU::NCCL)
endif()


set_target_properties(gpu_easygraph  PROPERTIES
    LINK_SEARCH_START_STATIC ON
    LINK_SEARCH_END_STATIC ON
)

# The single-device journal executor borrows scratch space from the caller.
# Ship both of its private libraries in the same Linux CUDA wheel as the
# partitioned backend, using the same toolkit and architecture list.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(arena_root "${CMAKE_CURRENT_SOURCE_DIR}/../easygraph/gpu/_arena/native")
    add_library(eggpu_native_bfs SHARED "${arena_root}/native_bridge.cu")
    add_library(device_delta_ieee_v3 SHARED "${arena_root}/device_delta_ieee_v3.cu")
    set(arena_lib_dir "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}")
    if(NOT arena_lib_dir)
        set(arena_lib_dir "${CMAKE_BINARY_DIR}")
    endif()
    # setup.py also sets a configuration-specific output directory for
    # cpp_easygraph. A Release build otherwise places both DSOs at wheel root.
    set(arena_output "${arena_lib_dir}/easygraph/gpu/_arena/lib")
    set_target_properties(eggpu_native_bfs device_delta_ieee_v3 PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
        LIBRARY_OUTPUT_DIRECTORY "${arena_output}"
        LIBRARY_OUTPUT_DIRECTORY_RELEASE "${arena_output}")
    add_dependencies(cpp_easygraph eggpu_native_bfs device_delta_ieee_v3)
endif()

# Prebuild the most common CUDA kernels for CuPy. Architectures follow
# the other CUDA targets. A source checkout or older toolchain uses NVRTC.
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.27 AND
   CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_library(eggpu_frontiers OBJECT compiled/frontiers.cu)
    set_target_properties(eggpu_frontiers PROPERTIES
        CUDA_FATBIN_COMPILATION ON
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
    target_include_directories(eggpu_frontiers PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../easygraph/gpu")
    set(frontier_output "${arena_lib_dir}/easygraph/gpu")
    add_custom_target(eggpu_cuda_bundle
        COMMAND ${CMAKE_COMMAND} -E make_directory "${frontier_output}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_OBJECTS:eggpu_frontiers> "${frontier_output}/_frontiers.fatbin"
        DEPENDS eggpu_frontiers
        VERBATIM)
    add_dependencies(cpp_easygraph eggpu_cuda_bundle)
endif()
