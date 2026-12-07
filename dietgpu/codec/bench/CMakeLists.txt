dietgpu_gpu_sources(CodecBench.cu)

add_executable(dietgpu_bench CodecBench.cu)
target_link_libraries(dietgpu_bench PRIVATE dietgpu_codec)
target_include_directories(dietgpu_bench PRIVATE
  $<BUILD_INTERFACE:${dietgpu_SOURCE_DIR}>
)

# Mixed encoded/raw batch, exercising ansDecodeBatchStrideMasked.
dietgpu_gpu_sources(MaskedDecodeTest.cu)

add_executable(dietgpu_masked_test MaskedDecodeTest.cu)
target_link_libraries(dietgpu_masked_test PRIVATE gpu_ans)
target_include_directories(dietgpu_masked_test PRIVATE
  $<BUILD_INTERFACE:${dietgpu_SOURCE_DIR}>
)
