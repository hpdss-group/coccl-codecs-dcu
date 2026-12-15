# coccl-codecs-dcu

**`rccl-coccl-dcu` 的压缩器插件 —— 海光 DCU（gfx936）上的字节级无损
`dietgpu` 与实验性 `sdp4bit`。** [English](README.md)

本仓库编译 ABI 9 共享库插件，由配套运行时仓库 `rccl-coccl-dcu` 在运行时加载，
不能单独使用。请把两个仓库克隆到同一级目录：

```
workspace/
├── rccl-coccl-dcu/       运行时仓库（打了补丁的 RCCL + 压缩器 SDK）
└── coccl-codecs-dcu/     本仓库
```

本仓库是 COCCL 生态的一部分：

- **上游：**[COCCL](https://github.com/hpdss-group/COCCL)，支持可插拔压缩的集合通信库
- **运行时：**[R-COCCL](https://github.com/HYGON-AI/R-COCCL-das)，COCCL 面向海光 DCU 的 ROCm/HIP 移植，已纳入海光光合组织；其 `rccl-coccl-dcu` 运行时负责加载本仓库的编解码插件

运行时另带两个透传插件（`raw`、`p2p`）；本仓库提供真正的压缩器：

| 插件 | 压缩算法 | 无损 | 状态 |
|---|---|---|---|
| `dietgpu` | DietGPU 浮点/整数压缩（HIP 移植） | **是，字节级** | 推荐 |
| `sdp4bit` | Hadamard 变换 + 4-bit 量化 | **否，有损** | 实验性 |

两者都实现**压缩器 ABI 9**，由运行时按
`compressor_plugins.library_path` + `lib<name>.so` 通过 `dlopen` 加载。

---

## 环境要求

| 组件 | 要求 |
|---|---|
| 硬件 | 海光 DCU，gfx936 |
| 软件栈 | DTK 26.04（`hipcc`）、CMake ≥ 3.21、GNU make |
| 运行时 | 已构建的 `rccl-coccl-dcu`，提供 |
| | `COCCL_ROOT=<runtime>/src/coccl-extend`（压缩器 SDK 头文件）和 |
| | `NCCL_INCLUDE=<runtime>/build/include`（生成的 `nccl.h`） |

**不要**把 `NCCL_INCLUDE` 指向 `/opt/dtk*/cuda`：那些 CUDA 兼容头文件会重复
定义 `int2`、`float2` 等向量类型，导致编译失败。

---

## 编译

### 推荐：由运行时统一构建两个仓库

在 `rccl-coccl-dcu` 中：

```bash
export RCCL_SRC=/path/to/rccl           # RCCL 2.22.3 源码树
export CODECS_DIR=/path/to/coccl-codecs-dcu   # 若与本仓同级可自动发现
make new
```

`make new` 会用 COCCL 运行时构建 RCCL，然后用正确的 `COCCL_ROOT`、
`NCCL_INCLUDE` 与输出目录调用本仓库 Makefile，并把 `libdietgpu.so`、
`libsdp4bit.so` 复制到运行时仓库的 `build/plugins/`。整理后的配置
（`build/cfg/*.toml`，`library_path = "../plugins"`）使用的就是这个目录。

### 单独编译压缩器

先在 `rccl-coccl-dcu` 中构建运行时：`make prepare && make rccl-build &&
make stage`（或直接 `make new`，它会整理头文件，也可能已经编译过本仓插件）。
然后：

```bash
export COCCL_ROOT=/path/to/rccl-coccl-dcu/src/coccl-extend
export NCCL_INCLUDE=/path/to/rccl-coccl-dcu/build/include
# 或：NCCL_INCLUDE=/path/to/rccl/build-extend/include
make -j"$(nproc)"                 # 两个插件
make dietgpu                      # 只编 libdietgpu.so
make sdp4bit                      # 只编 libsdp4bit.so
```

产物：`build/libdietgpu.so`、`build/libsdp4bit.so`。`sdp4bit` 文件大、编译慢
（数十分钟）；Makefile 已带上避免编译时间失控的 DTK 参数。

把 `.so` 复制到运行时配置指向的目录：

```bash
cp build/libdietgpu.so /path/to/runtime/build/plugins/
# 或打包目录：cp build/libdietgpu.so /opt/coccl/plugins/
```

插件名与配置名必须严格对应（`dietgpu` → `libdietgpu.so`）。只有列在
`compressor_plugins.compressors` 中的名字才会加载，即使目录里有其他 `.so`。
也可以在打包时直接带入：
`scripts/package.sh build /opt/coccl build/libdietgpu.so`。

---

## 开启压缩

压缩由运行时控制。指向已构建的运行时代码与配置：

```bash
source /path/to/runtime/build/env.sh    # 或 source /opt/coccl/env.sh
export COCCL_CONFIG_FILE=/path/to/runtime/build/cfg/2n8r-lossless.toml
```

运行时的参考配置已经列出 `dietgpu`（及 `p2p`），使用相对 TOML 文件的
`library_path = "../plugins"`，并带有按 2 节点 × 4 DCU 测得的固定门限。
2n8r 以外的拓扑：单节点配置保持原生，其他机器/rank 数应在目标机器上重新标定
（在运行时仓库中执行 `make calibrate-run`）。全部 TOML 字段与环境变量见
`rccl-coccl-dcu/docs/CONFIGURATION.md`。

**不存在** `COCCL_PLUGIN_PATH`；插件目录只由 `[compressor_plugins] library_path`
决定。`COCCL_ENABLE=1` 与 `NCCL_NCHANNELS_PER_PEER`（所有节点一致，参考值
`8`）等变量见运行时 README。

切换压缩器只需修改 TOML 中的 `compressor_plugins.compressors` 以及各作用域的
`compressor = "<name>"`，无需重编。作用域：`default` 是 flat/oneshot 路径，
`intra`/`inter` 是层级 twoshot/tripleshot 的两条腿；**`default` 也要设置**，
因为运行时回退时会读它。压缩器参数写在 `[normal.<op>.<scope>.config]`
下（如 dietgpu 的 `probBits = 10`），参数原样传给插件，未知键会被拒绝。

---

## 该用哪个压缩器

**`dietgpu` —— 推荐。** 字节级无损：AllGather/AllToAll 与原生逐字节一致；
整数 ReduceScatter/AllReduce 逐位一致；浮点规约只在浮点求和顺序上与原生不同
（实测约 2 ulp，量级 ~3 的结果上 `4.8e-7`）。启用 bf16 支持后 bf16 逐位一致。
若要求浮点规约逐位一致，请让规约走 `p2p` 或原生。`dietgpu` 已在完整 32 位
对抗模式（NaN、非规格化数、无穷、所有指数）上验证零比特错误。

**`sdp4bit` —— 实验性、有损，不要用于生产。** 它在 Hadamard 旋转后做 4/8-bit
量化，本质上是有损的，不属于无损路径。早期训练中看到的间歇性 NaN 是运行时
接收缓冲复用 bug，已在运行时 0.2.0 修复（`coccl_dcu@55e2690`）；压缩器本身
仍为实验性，不建议用于训练。它不声明无损能力，因此整型数据不会路由到它。

---

## 验证

在运行时仓库中（执行过 `make new` / `make tests` 后）：

```bash
make check       # 检查 build/lib 与 build/plugins（ldd、符号、dlopen）
make smoke       # 用 build/tests/all_gather_perf 跑内置 1n4r AllGather 冒烟
```

`make check` 必须输出 `COCCL_CHECK: PASS` 并列出 `libdietgpu.so`（若编了
`libsdp4bit.so` 也会列出）。默认 1n4r 冒烟配置强制使用 `dietgpu`；RCCL 报告
零越界时输出 `COCCL_SMOKE: PASS`。单节点压缩比原生慢 —— 这是正确性测试，
不是性能测试。

---

## 排障

| 现象 | 原因 | 处理 |
|---|---|---|
| `int2` / `float2` 重复定义 | `NCCL_INCLUDE` 指向了 `/opt/dtk*/cuda` | 改用 `build/include` 或 `build-extend/include` |
| `error: NCCL_INCLUDE does not contain nccl.h` | 运行时还没构建 | 先在 `rccl-coccl-dcu` 里 `make new` |
| `error: COCCL_ROOT=... has no include/compressor_plugin` | 运行时路径不对 | 设为 `<runtime>/src/coccl-extend` |
| `error: DIETGPU_SRC_ROOT ... is not a dietgpu tree` | 内置 codec 目录缺失 | 保持仓库原样 |
| `failed to open compressor .../lib<name>.so` | 没复制、名字不符或 `library_path` 不对 | 安装 `lib<name>.so` 并在 `compressors` 列出 `<name>` |
| ABI 告警 / 插件被拒绝 | 插件针对另一套运行时编译 | 用本运行时的 `COCCL_ROOT` 重编（ABI 9） |
| `sdp4bit` 编译非常慢 | 大模板内核 | 用 `make -j`；`sdp4bit/Makefile` 已带 DTK 参数 |
| 压缩后更慢 | 单节点、小消息、门限未标定 | 单节点无链路可省；调高门限；按拓扑标定 |

用 `NCCL_DEBUG=INFO` 可看到第一条插件相关告警；运行时会按原因
（`threshold`、`unsupported-shape`、`plugin-rejected` 等）对每次原生回退打印
一次日志。

---

## 编写自己的压缩器

公开 SDK 头文件位于 `rccl-coccl-dcu/src/coccl-extend/include/compressor_plugin/`。
插件只包含这些公开头文件，定义带强类型 `Config`、`compress()`、`decompress()`
的 `Compressor`，用 `COCCL_REGISTER_COMPRESSOR("name", Compressor)` 注册，并
编译为实现 ABI 9 的 `lib<name>.so`。可选接口：`encodedSizeBound()`、
`decompressReduce()` / `decompressReduceCompress()`、`kBytewiseLossless`。
所有 GPU 工作必须提交到 `Context::stream()`；回调不得分配/注册内存、通信或
同步主机。完整契约与示例见 `rccl-coccl-dcu/docs/compressor-abi.md`。

---

## 目录结构、许可证与来源

```
dietgpu/adapter/   COCCL ABI-9 适配层 + CMake 构建（BSD-3-Clause）
dietgpu/codec/     Meta DietGPU 的 HIP 移植（MIT）
sdp4bit/           SDP4Bit 适配层与源码 + HIP Makefile（Apache-2.0）
sdp4bit/hadamard/  快速 Hadamard 变换（Tri Dao，BSD-3-Clause）
LICENSES/          上游许可证文本
NOTICE, UPSTREAM.md  修改声明与来源
```

再分发时保留原始版权与许可声明；修改声明见 [`NOTICE`](NOTICE)。分发插件二进制
时请同时附带 `LICENSES/` 与 `NOTICE`。来源见 [`UPSTREAM.md`](UPSTREAM.md)。
