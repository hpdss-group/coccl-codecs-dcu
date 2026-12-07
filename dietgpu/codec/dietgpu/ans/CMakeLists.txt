set(ANS_GPU_SOURCES
  GpuANSDecode.cu
  GpuANSEncode.cu
  GpuANSInfo.cu
)
dietgpu_gpu_sources(${ANS_GPU_SOURCES})

add_library(gpu_ans SHARED ${ANS_GPU_SOURCES})
add_dependencies(gpu_ans dietgpu_utils)

target_include_directories(gpu_ans PUBLIC
  $<BUILD_INTERFACE:${dietgpu_SOURCE_DIR}>
)
target_link_libraries(gpu_ans PUBLIC
  dietgpu_utils
)
if(DIETGPU_HAVE_GLOG)
  target_link_libraries(gpu_ans PRIVATE glog::glog)
endif()

if(DIETGPU_HAVE_GTEST)
  add_executable(ans_test ANSTest.cu)
  dietgpu_gpu_sources(ANSTest.cu)
  target_link_libraries(ans_test gpu_ans gtest_main)
  gtest_discover_tests(ans_test)

  add_executable(ans_statistics_test ANSStatisticsTest.cu)
  dietgpu_gpu_sources(ANSStatisticsTest.cu)
  target_link_libraries(ans_statistics_test gpu_ans gtest_main dietgpu_utils)
  gtest_discover_tests(ans_statistics_test)

  add_executable(batch_prefix_sum_test BatchPrefixSumTest.cu)
  dietgpu_gpu_sources(BatchPrefixSumTest.cu)
  target_link_libraries(batch_prefix_sum_test gpu_ans gtest_main)
  gtest_discover_tests(batch_prefix_sum_test)
endif()
