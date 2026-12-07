/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// The subset of glog this library actually uses: LOG(severity) and the
// CHECK family. Two build modes:
//
//   DIETGPU_USE_GLOG (default when glog is present) -> #include "dietgpu/utils/Logging.h"
//   otherwise                                       -> a ~100 line fallback
//
// The fallback exists so the codec can be built and benchmarked on its own
// (`-DDIETGPU_STANDALONE=ON`), without glog, gtest, PyTorch or NCCL.
//
// Severity filter: DIETGPU_LOG_LEVEL = 0 (INFO) .. 3 (FATAL), default 1
// (i.e. WARNING and above are printed). Fatal checks always abort.

#pragma once

#if defined(DIETGPU_USE_GLOG)

#include <glog/logging.h>

#else

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>

namespace dietgpu {
namespace logging {

enum Level { INFO = 0, WARNING = 1, ERROR = 2, FATAL = 3 };

inline int minLevel() {
  static const int level = [] {
    const char* s = ::getenv("DIETGPU_LOG_LEVEL");
    if (!s) {
      return (int)WARNING;
    }
    return ::atoi(s);
  }();
  return level;
}

class Message {
 public:
  Message(Level level, const char* file, int line, bool fatal)
      : level_(level), fatal_(fatal) {
    if (level_ >= minLevel() || fatal_) {
      buf_ << '[' << levelName(level_) << "] " << shortFile(file) << ':'
           << line << ' ';
    } else {
      muted_ = true;
    }
  }

  ~Message() {
    if (!muted_) {
      buf_ << '\n';
      std::cerr << buf_.str();
      std::cerr.flush();
    }
    if (fatal_) {
      std::abort();
    }
  }

  std::ostream& stream() {
    return buf_;
  }

  static const char* levelName(Level l) {
    switch (l) {
      case INFO:
        return "INFO";
      case WARNING:
        return "WARNING";
      case ERROR:
        return "ERROR";
      default:
        return "FATAL";
    }
  }

  static const char* shortFile(const char* p) {
    const char* s = std::strrchr(p, '/');
    return s ? s + 1 : p;
  }

 private:
  Level level_;
  bool fatal_;
  bool muted_ = false;
  std::ostringstream buf_;
};

// Lets `Voidify() & (stream << ...)` be used as a statement expression, the
// same trick glog uses.
struct Voidify {
  void operator&(std::ostream&) const {}
};

} // namespace logging
} // namespace dietgpu

#define DIETGPU_LOG_STREAM(severity) \
  ::dietgpu::logging::Message(       \
      ::dietgpu::logging::severity, __FILE__, __LINE__, false) \
      .stream()

#define LOG(severity) DIETGPU_LOG_STREAM(severity)

// Same shape as glog: a `while` whose body is a single log-message
// expression, so `CHECK_EQ(a, b) << "extra";` parses (the trailing `<<`
// extends the message stream, not the loop).
#define DIETGPU_CHECK_OP(a, b, op, opname)                              \
  while (!((a) op (b)))                                                 \
    ::dietgpu::logging::Voidify() &                                     \
        (::dietgpu::logging::Message(                                   \
             ::dietgpu::logging::FATAL, __FILE__, __LINE__, true)       \
             .stream()                                                  \
         << "Check failed: " #a " " opname " " #b " ")

#define CHECK(cond)                                                     \
  while (!(cond))                                                       \
    ::dietgpu::logging::Voidify() &                                     \
        (::dietgpu::logging::Message(                                   \
             ::dietgpu::logging::FATAL, __FILE__, __LINE__, true)       \
             .stream()                                                  \
         << "Check failed: " #cond " ")

#define CHECK_EQ(a, b) DIETGPU_CHECK_OP(a, b, ==, "==")
#define CHECK_NE(a, b) DIETGPU_CHECK_OP(a, b, !=, "!=")
#define CHECK_LT(a, b) DIETGPU_CHECK_OP(a, b, <, "<")
#define CHECK_LE(a, b) DIETGPU_CHECK_OP(a, b, <=, "<=")
#define CHECK_GT(a, b) DIETGPU_CHECK_OP(a, b, >, ">")
#define CHECK_GE(a, b) DIETGPU_CHECK_OP(a, b, >=, ">=")

#define DCHECK(cond) CHECK(cond)
#define DCHECK_EQ(a, b) CHECK_EQ(a, b)
#define DCHECK_NE(a, b) CHECK_NE(a, b)

#define VLOG(n) LOG(INFO)

#endif // DIETGPU_USE_GLOG
