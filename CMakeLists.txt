cmake_minimum_required(VERSION 3.16)
project(kinfu_teaching LANGUAGES CXX)

option(KINFU_ENABLE_CUDA "Build CUDA backend skeleton when CUDA compiler is available" OFF)
option(KINFU_BUILD_TESTS "Build lightweight unit tests" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(PCL 1.10 REQUIRED COMPONENTS common io registration filters kdtree features surface)

add_library(kinfu_teaching_lib
  src/core/se3.cpp
  src/io/dataset_reader.cpp
  src/tracking/frame_pyramid.cpp
  src/tracking/icp.cpp
  src/fusion/tsdf_volume.cpp
  src/cuda/cuda_backend_stub.cpp
)

target_include_directories(kinfu_teaching_lib
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PCL_INCLUDE_DIRS}
)

target_link_libraries(kinfu_teaching_lib
  PUBLIC
    Eigen3::Eigen
    ${OpenCV_LIBS}
    ${PCL_LIBRARIES}
)

target_compile_options(kinfu_teaching_lib PRIVATE -Wall -Wextra -Wpedantic)

target_compile_definitions(kinfu_teaching_lib PUBLIC KINFU_WITH_CUDA=0)

if(KINFU_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    add_library(kinfu_cuda_skeleton src/cuda/cuda_backend_skeleton.cu)
    set_target_properties(kinfu_cuda_skeleton PROPERTIES CUDA_STANDARD 14)
    target_compile_definitions(kinfu_teaching_lib PUBLIC KINFU_WITH_CUDA=1)
    target_link_libraries(kinfu_teaching_lib PUBLIC kinfu_cuda_skeleton)
  else()
    message(WARNING "KINFU_ENABLE_CUDA=ON but CUDA compiler was not found. Building CPU-only.")
  endif()
endif()

add_executable(kinfu_teaching apps/kinfu_teaching_main.cpp)
target_link_libraries(kinfu_teaching PRIVATE kinfu_teaching_lib)

add_executable(icp_pair_demo apps/icp_pair_demo.cpp)
target_link_libraries(icp_pair_demo PRIVATE kinfu_teaching_lib)

add_executable(pcl_icp_baseline apps/pcl_icp_baseline.cpp)
target_link_libraries(pcl_icp_baseline PRIVATE kinfu_teaching_lib)

if(KINFU_BUILD_TESTS)
  enable_testing()

  add_executable(test_se3 tests/test_se3.cpp)
  target_link_libraries(test_se3 PRIVATE kinfu_teaching_lib)
  add_test(NAME test_se3 COMMAND test_se3)

  add_executable(test_tsdf tests/test_tsdf.cpp)
  target_link_libraries(test_tsdf PRIVATE kinfu_teaching_lib)
  add_test(NAME test_tsdf COMMAND test_tsdf)
endif()
