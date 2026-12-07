add_library(dietgpu_utils SHARED
  DeviceUtils.cpp
  StackDeviceMemory.cpp
)

target_include_directories(dietgpu_utils PUBLIC
  $<BUILD_INTERFACE:${dietgpu_SOURCE_DIR}>
)
target_link_libraries(dietgpu_utils PUBLIC
  ${DIETGPU_GPU_RUNTIME}
)
if(DIETGPU_HAVE_GLOG)
  target_link_libraries(dietgpu_utils PUBLIC glog::glog)
endif()

# hib/hip_runtime.h refuses to be parsed unless exactly one platform is
# selected. hipcc defines this for HIP sources; plain g++ building the .cpp
# files needs it spelled out.
if(DIETGPU_BACKEND STREQUAL "HIP")
  target_compile_definitions(dietgpu_utils PUBLIC
    $<$<COMPILE_LANGUAGE:CXX>:__HIP_PLATFORM_AMD__>
  )
endif()
