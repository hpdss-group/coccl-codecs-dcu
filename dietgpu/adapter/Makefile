SHELL := /usr/bin/env bash
MAKEFLAGS += -r
.SUFFIXES:

# Build the COCCL ABI-9 adapter around the vendored dietgpu codec.
#
#   make -C dietgpu/adapter
#   COCCL_ROOT=/path/to/rccl-coccl-dcu/src/coccl-extend make -C dietgpu/adapter
#
# Variables:
#   COCCL_ROOT        COCCL SDK root (contains include/compressor_plugin/)
#   NCCL_INCLUDE      directory containing nccl.h
#   DIETGPU_SRC_ROOT  dietgpu codec tree (default: ../codec)
#   BUILD             output directory (default: ../../build)
#   HIP_ARCH          gfx target (default: gfx936)

COCCL_ROOT ?= ../../../rccl-coccl-dcu/src/coccl-extend
NCCL_INCLUDE ?=
DIETGPU_SRC_ROOT ?= $(abspath ../codec)
BUILD ?= $(abspath ../../build)
HIP_ARCH ?= gfx936
CMAKE ?= cmake
JOBS ?= $(shell nproc 2>/dev/null || echo 8)

OBJDIR := $(BUILD)/obj/dietgpu
LIBDIR := $(BUILD)
PLUGIN_SO := $(LIBDIR)/libdietgpu.so

all: build

.PHONY: configure build clean
configure:
	@test -d "$(COCCL_ROOT)/include/compressor_plugin" || \
	  { echo "error: COCCL_ROOT=$(COCCL_ROOT) has no include/compressor_plugin; set COCCL_ROOT" >&2; exit 1; }
	@test -n "$(NCCL_INCLUDE)" -a -f "$(NCCL_INCLUDE)/nccl.h" || \
	  { echo "error: NCCL_INCLUDE does not contain nccl.h; set NCCL_INCLUDE" >&2; exit 1; }
	@test -f "$(DIETGPU_SRC_ROOT)/dietgpu/ans/GpuANSCodec.h" || \
	  { echo "error: DIETGPU_SRC_ROOT=$(DIETGPU_SRC_ROOT) is not a dietgpu tree" >&2; exit 1; }
	mkdir -p $(OBJDIR) $(LIBDIR)
	$(CMAKE) -S . -B $(OBJDIR) \
	  -DCMAKE_BUILD_TYPE=Release \
	  -DDIETGPU_SRC_ROOT=$(DIETGPU_SRC_ROOT) \
	  -DCMAKE_LIBRARY_OUTPUT_DIRECTORY=$(LIBDIR) \
	  -DCMAKE_ARCHIVE_OUTPUT_DIRECTORY=$(OBJDIR)/lib \
	  -DCOCCL_INCLUDE_DIR=$(COCCL_ROOT)/include \
	  -DCOCCL_NCCL_INCLUDE_DIR=$(NCCL_INCLUDE) \
	  -DCMAKE_HIP_ARCHITECTURES=$(HIP_ARCH)

build: configure
	+$(CMAKE) --build $(OBJDIR) --target dietgpu --parallel $(JOBS)
	@test -f $(PLUGIN_SO)

clean:
	rm -rf $(OBJDIR) $(PLUGIN_SO)
