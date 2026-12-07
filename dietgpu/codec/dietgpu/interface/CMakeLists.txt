dietgpu_gpu_sources(DietGpuCodec.cu)

add_library(dietgpu_codec SHARED
  DietGpuCodec.cu
)
add_dependencies(dietgpu_codec gpu_float_compress)

target_include_directories(dietgpu_codec PUBLIC
  $<BUILD_INTERFACE:${dietgpu_SOURCE_DIR}>
)
target_link_libraries(dietgpu_codec PUBLIC
  gpu_float_compress
)
if(DIETGPU_HAVE_GLOG)
  target_link_libraries(dietgpu_codec PRIVATE glog::glog)
endif()

if(DIETGPU_HAVE_GTEST)
  add_executable(dietgpu_codec_test DietGpuCodecTest.cu)
  dietgpu_gpu_sources(DietGpuCodecTest.cu)
  target_link_libraries(dietgpu_codec_test dietgpu_codec gtest_main)
  gtest_discover_tests(dietgpu_codec_test)
endif()
