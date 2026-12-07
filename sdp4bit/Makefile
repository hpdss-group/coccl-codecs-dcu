SHELL := /usr/bin/env bash
MAKEFLAGS += -r
.SUFFIXES:

# Build the SDP4Bit COCCL ABI-9 plugin with HIP.
#
#   make -C sdp4bit
#
# Variables:
#   COCCL_ROOT    COCCL SDK root (contains include/compressor_plugin/)
#   NCCL_INCLUDE  directory containing nccl.h
#   BUILD         output directory (default: ../build)
#   HIP_ARCH      gfx target (default: gfx936)

COCCL_ROOT ?= ../../rccl-coccl-dcu/src/coccl-extend
NCCL_INCLUDE ?=
BUILD ?= $(abspath ../build)
HIP_ARCH ?= gfx936
HIPCC ?= hipcc

OBJDIR := $(BUILD)/obj/sdp4bit
PLUGIN_SO := $(BUILD)/libsdp4bit.so

SRCS := $(wildcard ./*.cu quantization/*.cu hadamard/*.cu)
OBJS := $(patsubst %.cu,$(OBJDIR)/%.o,$(SRCS))

INCFLAGS := -I. -Iincludes -I$(COCCL_ROOT)/include -I$(NCCL_INCLUDE)
HIPFLAGS := -O3 -fPIC -std=c++17 --offload-arch=$(HIP_ARCH) \
            -mllvm -disable-speculative-loop-unswitch=true \
            -D__HIP_PLATFORM_AMD__ -DHIP_ENABLE_WARP_SYNC_BUILTINS \
            -DBF16_AVAILABLE \
            -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ \
            -U__CUDA_NO_HALF2_OPERATORS__ -U__CUDA_NO_BFLOAT16_OPERATORS__ \
            -U__CUDA_NO_BFLOAT16_CONVERSIONS__ -U__CUDA_NO_BFLOAT162_OPERATORS__ \
            -U__CUDA_NO_BFLOAT162_CONVERSIONS__

all: $(PLUGIN_SO)

$(OBJDIR)/%.o: %.cu
	@mkdir -p $(dir $@)
	$(HIPCC) $(HIPFLAGS) $(INCFLAGS) -c $< -o $@

$(PLUGIN_SO): $(OBJS)
	@mkdir -p $(dir $@)
	$(HIPCC) -shared $(OBJS) -o $@

clean:
	rm -rf $(OBJDIR) $(PLUGIN_SO)

.PHONY: all clean
