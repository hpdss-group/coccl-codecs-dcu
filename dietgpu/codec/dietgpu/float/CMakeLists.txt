set(FLOAT_GPU_SOURCES
  GpuFloatCompress.cu
  GpuFloatDecompress.cu
  GpuFloatInfo.cu
)
dietgpu_gpu_sources(${FLOAT_GPU_SOURCES})

add_library(gpu_float_compress SHARED ${FLOAT_GPU_SOURCES})
add_dependencies(gpu_float_compress gpu_ans dietgpu_utils)

target_include_directories(gpu_float_compress PUBLIC
  $<BUILD_INTERFACE:${dietgpu_SOURCE_DIR}>
)
target_link_libraries(gpu_float_compress PUBLIC
  gpu_ans
  dietgpu_utils
)
if(DIETGPU_HAVE_GLOG)
  target_link_libraries(gpu_float_compress PRIVATE glog::glog)
endif()

if(DIETGPU_HAVE_GTEST)
  add_executable(float_test FloatTest.cu)
  dietgpu_gpu_sources(FloatTest.cu)
  target_link_libraries(float_test gpu_float_compress gtest_main)
  gtest_discover_tests(float_test)
endif()
