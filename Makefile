# Build the COCCL ABI-9 codec plugins for Hygon DCU.
#
#   make -j"$(nproc)"
#   COCCL_ROOT=/path/to/rccl-coccl-dcu/src/coccl-extend make -j"$(nproc)"
#
# Outputs: build/libdietgpu.so, build/libsdp4bit.so
#
# COCCL_ROOT and NCCL_INCLUDE are exported to the sub-makes. NCCL_INCLUDE must
# point at a directory containing the RCCL-generated nccl.h, normally
# <rccl-source>/build-extend/include.

COCCL_ROOT ?= ../rccl-coccl-dcu/src/coccl-extend
NCCL_INCLUDE ?=
HIP_ARCH ?= gfx936
BUILD ?= $(abspath build)
export COCCL_ROOT NCCL_INCLUDE HIP_ARCH BUILD

all: dietgpu sdp4bit

dietgpu:
	$(MAKE) -C dietgpu/adapter

sdp4bit:
	$(MAKE) -C sdp4bit

clean:
	$(MAKE) -C dietgpu/adapter clean
	$(MAKE) -C sdp4bit clean
	rm -rf $(BUILD)

.PHONY: all dietgpu sdp4bit clean
