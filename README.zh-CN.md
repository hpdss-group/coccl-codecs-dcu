# coccl-codecs-dcu

**`rccl-coccl-dcu` 的压缩器插件 —— 海光 DCU（gfx936）上的无损 `dietgpu`
与实验性 `sdp4bit`。** [English](README.md)

本仓库不能单独使用。它编译出共享库（`.so`），由配套仓库
`rccl-coccl-dcu`（把它克隆到本仓库旁边）的压缩层在运行时加载。如果你还没有
编译那个运行时，请先读它的 README，再回到这里。

本仓库是 COCCL 生态的一部分：

- **上游：**[COCCL](https://github.com/hpdss-group/COCCL)，支持可插拔压缩的集合通信库
- **运行时：**[R-COCCL](https://github.com/HYGON-AI/R-COCCL-das)，COCCL 面向海光 DCU 的 ROCm/HIP 移植，已纳入海光光合软件栈；其 `rccl-coccl-dcu` 运行时负责加载本仓库的编解码插件

```
  coccl-codecs-dcu（本仓库）                rccl-coccl-dcu（运行时）
  ────────────────────────────              ────────────────────────
  make  ──▶ build/libdietgpu.so  ──复制──▶  rccl/build-extend/coccl_plugins/
           build/libsdp4bit.so               （或 <bundle>/plugins/）

  应用 ──▶ librccl.so（打过补丁）──dlopen──▶ libdietgpu.so
                     ▲
                     └── 由一份 TOML 配置选择
```

---

## 从哪里开始读

| 我想…… | 看这里 |
|---|---|
| 编译压缩器 | [§4](#4-分步编译) |
| 装进运行时 | [§5](#5-安装插件) |
| 开启压缩 | [§6](#6-开启压缩) |
| 切换压缩器 | [§7](#7-切换压缩器) |
| 在 dietgpu 和 sdp4bit 之间选择 | [§8](#8-该用哪个压缩器) |
| 修编译/加载错误 | [§10](#10-排障) |

---

## 1. 本仓库包含什么

| 插件 | 压缩算法 | 无损 | 状态 |
|---|---|---|---|
| `dietgpu` | DietGPU 浮点/整数压缩（HIP 移植） | **是，字节级** | 推荐 |
| `sdp4bit` | Hadamard 变换 + 4-bit 量化 | **否，有损** | 实验性 —— 不要用于训练 |

两者都是普通共享库，实现运行时的**压缩器 ABI 9**。它们不含任何 RCCL 内部
代码，由运行时从配置里的 `compressor_plugins.library_path` 目录
`dlopen` 加载。

运行时还自带两个零压缩插件（`raw`、`p2p`），它们不属于本仓库 —— 编译完
运行时你就有了。

---

## 2. 环境要求

| 组件 | 要求 |
|---|---|
| 硬件 | 海光 DCU，gfx936 |
| 软件栈 | DTK 26.04（`hipcc`）、ROCm/HIP 6.3.x |
| 构建工具 | GNU make、`cmake` ≥ 3.21（dietgpu 内部用 CMake） |
| 运行时源码 | `rccl-coccl-dcu` —— 提供公开压缩器 SDK 头文件 |
| RCCL 构建树 | 已编译的 RCCL 树，提供生成的 `nccl.h` |

推荐目录布局 —— 默认路径假设两个仓库并排、RCCL 树也放在旁边：

```
workspace/
├── rccl-coccl-dcu/       运行时仓库（SDK 头文件）
├── coccl-codecs-dcu/     本仓库
└── rccl/                 打过补丁并编译好的 RCCL（build-extend/include/nccl.h）
```

每次构建都必需两个变量：

| 变量 | 必须指向 |
|---|---|
| `COCCL_ROOT` | `<rccl-coccl-dcu>/src/coccl-extend`（含 `include/compressor_plugin/`） |
| `NCCL_INCLUDE` | `<rccl>/build-extend/include`（含生成的 `nccl.h`） |

> **不要**用 `/opt/dtk-*/cuda` 下的 CUDA 兼容头文件。它们定义了冲突的向量
> 类型（`int2`、`float2` 等），编译会失败。

---

## 3. 先编译运行时

压缩器需要 SDK 头文件和编译出的 `nccl.h`。在运行时仓库里：

```bash
./rccl-coccl-dcu/scripts/prepare.sh rccl
./rccl-coccl-dcu/scripts/build.sh rccl "$(nproc)"
```

这一步也会生成 `rccl/build-extend/coccl_plugins/`，即默认插件目录。详细说明
见运行时 README。

---

## 4. 分步编译

在包含两个仓库的目录下执行。

### 4.1 编译两个压缩器

```bash
cd coccl-codecs-dcu
COCCL_ROOT=$PWD/../rccl-coccl-dcu/src/coccl-extend \
NCCL_INCLUDE=$PWD/../rccl/build-extend/include \
make -j"$(nproc)"
```

产物：

```text
build/libdietgpu.so
build/libsdp4bit.so
```

### 4.2 或者只编其中一个

```bash
make dietgpu     # 只编 libdietgpu.so
make sdp4bit     # 只编 libsdp4bit.so
```

同样需要 `COCCL_ROOT` / `NCCL_INCLUDE`；建议先 export 一次，后面就不用在每条
命令里重复：

```bash
export COCCL_ROOT=$PWD/../rccl-coccl-dcu/src/coccl-extend
export NCCL_INCLUDE=$PWD/../rccl/build-extend/include
make -j"$(nproc)"
```

`sdp4bit` 文件大、编译慢（本环境下 `-j8` 约 15–20 分钟）；Makefile 里已经
带上了避免编译时间失控的 DTK 专用参数。

如果构建报 `error: NCCL_INCLUDE does not contain nccl.h`，说明 RCCL 树还没
编好 —— 回到 §3。

---

## 5. 安装插件

运行时按名字 `NAME` 查找 `<library_path>/libNAME.so`。把 `.so` 复制进你所用
布局的插件目录。

**构建树布局（开发）：**

```bash
cp build/libdietgpu.so ../rccl/build-extend/coccl_plugins/
```

然后在配置里指向该目录：

```toml
[compressor_plugins]
compressors = ["dietgpu"]
library_path = "/abs/path/to/rccl/build-extend/coccl_plugins"
```

**打包目录（部署，由运行时的 `scripts/package.sh` 生成）：**

```bash
cp build/libdietgpu.so /opt/coccl/plugins/
```

打包目录的参考配置已经使用 `library_path = "../plugins"`（相对
`<bundle>/cfg/`），不需要改路径；如果 `compressors` 里还没有 `"dietgpu"`，
加上即可。

> 文件名和配置名必须完全对应：`dietgpu` → `libdietgpu.so`。没有列在
> `compressor_plugins.compressors` 里的插件即使文件存在也不会被加载。

也可以在打包时直接带进去，不用动构建树：

```bash
./rccl-coccl-dcu/scripts/package.sh rccl /opt/coccl build/libdietgpu.so
```

---

## 6. 开启压缩

压缩由运行时控制，不是由插件控制。两个必需的环境变量：

```bash
export COCCL_ENABLE=1
export COCCL_CONFIG_FILE=/path/to/config.toml
export LD_LIBRARY_PATH=<打过补丁的 librccl.so 目录>:<插件目录>:$LD_LIBRARY_PATH
```

最小配置（让所有 AllGather 都走 dietgpu）：

```toml
[compressor_plugins]
compressors = ["dietgpu"]
library_path = "/abs/path/to/plugins"

[normal.all_gather]
threshold_bytes = 0
[normal.all_gather.default]
compressor = "dietgpu"
[normal.all_gather.default.config]
probBits = 10
[normal.all_gather.intra]
compressor = "dietgpu"
[normal.all_gather.inter]
compressor = "dietgpu"
```

应用照常运行，不需要链接本仓库的任何东西。

生产配置请使用运行时仓库的 `configs/2n8r-lossless.toml`（固定尺寸门限，
按 2 节点 × 4 DCU 标定），完整配置项见
`rccl-coccl-dcu/docs/CONFIGURATION.md`。

### 这里相关的环境变量

| 变量 | 作用 |
|---|---|
| `COCCL_ENABLE=1` | 打开压缩层 |
| `COCCL_CONFIG_FILE` | 指定压缩器和目录的 TOML 文件 |
| `LD_LIBRARY_PATH` | 必须能找到打过补丁的 `librccl.so`；顺手加上插件目录也方便 |
| `NCCL_NCHANNELS_PER_PEER` | **所有节点必须一致**；参考配置用 `8` |

不存在 `COCCL_PLUGIN_PATH`；插件目录只由 TOML 里的 `library_path` 决定。

---

## 7. 切换压缩器

切换只是改配置，不用重新编译：

1. 确认目标 `lib<name>.so` 在插件目录里
   （`libdietgpu.so`、`libp2p.so`、`libraw.so` 等）；
2. 把名字加入 `compressor_plugins.compressors`；
3. 在你想要的集合通信和作用下写上 `compressor = "<name>"`。

示例 —— AllGather 用 dietgpu，AllReduce 用运行时的透传插件：

```toml
[compressor_plugins]
compressors = ["dietgpu", "p2p"]
library_path = "/abs/path/to/plugins"

[normal.all_gather]
threshold_bytes = 268435456
[normal.all_gather.default]
compressor = "dietgpu"
[normal.all_gather.intra]
compressor = "dietgpu"
[normal.all_gather.inter]
compressor = "dietgpu"

[normal.all_reduce]
threshold_bytes = 134217728
[normal.all_reduce.default]
compressor = "p2p"
[normal.all_reduce.intra]
compressor = "p2p"
[normal.all_reduce.inter]
compressor = "p2p"
```

作用域一句话：`default` 是 flat/oneshot 路径，`intra`/`inter` 是层级
（twoshot/tripleshot）路径的两条腿；**`default` 也要配**，因为层级算法不可用
时运行时会回退到它。

压缩器参数写在 `.config` 下，例如
`[normal.all_gather.inter.config]` 里写 `probBits = 10`。参数原样传给插件；
不认识的键会被拒绝。

---

## 8. 该用哪个压缩器

**`dietgpu` —— 用这个。** 字节级无损、推荐；已在 1 节点 × 4 DCU 和
2 节点 × 4 DCU 上验证。AllGather、AllToAll 收到的数据与原生逐字节相同；
整数规约逐位相同；浮点规约与原生只差浮点求和顺序（实测约 2 ulp，量级 ~3 的
结果上 `4.8e-7`）。如果要求浮点规约逐位一致，就让规约走 `p2p`（不压缩）或
原生。

**`sdp4bit` —— 不要用在生产。** 它在传输前做 Hadamard 变换和 4-bit 量化，
本质上是有损的。训练路径上观察到可复现的 NaN（解压-规约分发），目前未解决。
它只用于研究和 A/B 实验。该插件不声明无损能力，因此整型数据不会走它。

完整验证结论见 `rccl-coccl-dcu/docs/CORRECTNESS.md`。

---

## 9. 验证插件

安装后：

```bash
./rccl-coccl-dcu/scripts/check.sh ../rccl
```

检查脚本会列出 `build-extend/coccl_plugins/` 下的每个插件，检查依赖、确认
导出 `cocclGetCompressorPlugin`，并做 `dlopen`。预期：

```
OK   libdietgpu.so
COCCL_CHECK: PASS
```

单节点快速正确性测试（需要一个 AllGather 基准程序）：

```bash
SMOKE_BIN=/path/to/allgather \
./rccl-coccl-dcu/scripts/smoke.sh 1n4r 67108864 5
```

默认 1n4r 配置强制每次调用都走 dietgpu；每个 rank 必须报告 `correct=yes`
（CC-Bench）或 `Correct: YES`，脚本最后打印 `COCCL_SMOKE: PASS`。单节点压缩
比原生慢 —— 这是正确性测试，不是性能测试。

---

## 10. 排障

| 现象 | 原因 | 处理 |
|---|---|---|
| `int2` / `float2` 重复定义 | `NCCL_INCLUDE` 指向了 `/opt/dtk-*/cuda`，而不是 `build-extend/include` | 设为 `NCCL_INCLUDE=<rccl>/build-extend/include` |
| `error: NCCL_INCLUDE does not contain nccl.h` | RCCL 树没编译 | 先编运行时（§3） |
| `error: COCCL_ROOT=... has no include/compressor_plugin` | 运行时路径不对 | 指向 `rccl-coccl-dcu/src/coccl-extend` |
| `error: DIETGPU_SRC_ROOT ... is not a dietgpu tree` | 内置 codec 目录缺失或路径不对 | 保持仓库原样，或通过 adapter Makefile 传 `-DDIETGPU_SRC_ROOT=` |
| 运行时 `failed to open compressor .../lib<name>.so` | 文件没复制、名字不符、`library_path` 不对 | 安装 `lib<name>.so`，并在 `compressor_plugins.compressors` 里列出 `<name>` |
| ABI 告警 / 插件被拒绝 | 插件是用另一套运行时（ABI ≠ 9）编的 | 用本运行时的 `COCCL_ROOT` 重新编译 |
| `sdp4bit` 编译非常慢 | 模板内核很大；DTK 优化器 | `sdp4bit/Makefile` 已带
`-mllvm -disable-speculative-loop-unswitch=true`；用 `make -j` |
| 压缩能跑但更慢 | 单节点、消息太小、门限没标定 | 单节点没有链路可省；提高 `threshold_bytes`；按拓扑重新标定 |

用 `NCCL_DEBUG=INFO` 可以看到第一条与插件相关的告警；运行时会按原因
（`threshold`、`unsupported-shape`、`plugin-rejected` 等）对每次原生回退
打印一次日志。

---

## 11. 编写自己的压缩器

公开 SDK 在运行时仓库里：

```text
rccl-coccl-dcu/src/coccl-extend/include/compressor_plugin/coccl_compressor_plugin.h
rccl-coccl-dcu/src/coccl-extend/include/compressor_plugin/detail/coccl_compressor_abi.h
```

一个插件需要：

1. 只包含公开 SDK 头文件（绝不要包含 `core/` 下的头文件）；
2. 定义 `Compressor`，实现强类型 `Config`、`compress()`、`decompress()`；
3. 用 `COCCL_REGISTER_COMPRESSOR("name", Compressor)` 注册；
4. 编译成 ABI 9 的 `lib<name>.so`。

可选接口：`encodedSizeBound()`（host 侧上界）、`decompressReduce()` /
`decompressReduceCompress()`（融合路径）、`kBytewiseLossless`（启用整型
路由）。所有 GPU 工作必须提交到 `Context::stream()`；codec 回调里不能分配
内存、注册内存、通信或同步 host。

完整契约和最小示例见 `rccl-coccl-dcu/docs/compressor-abi.md`。

---

## 12. 仓库结构

```
dietgpu/adapter/   COCCL ABI-9 适配层 + CMake 构建（本项目，BSD-3）
dietgpu/codec/     内置的 HIP 移植 DietGPU 源码（Meta，MIT）
sdp4bit/           SDP4Bit 源码 + 适配层 + 独立 Makefile
sdp4bit/hadamard/  fast Hadamard transform（Tri Dao，BSD-3）
LICENSES/          上游许可证文本
NOTICE             上游项目与修改声明
UPSTREAM.md        各部分来源
```

---

## 13. 许可证与来源

本仓库包含**三种不同许可证**的代码：

| 目录 / 组件 | 来源 | 许可证 |
|---|---|---|
| `dietgpu/adapter/` | 本项目 | BSD-3-Clause |
| `dietgpu/codec/` | Meta DietGPU（HIP 移植） | MIT |
| `sdp4bit/` | Microsoft sdp4bit | Apache-2.0 |
| `sdp4bit/hadamard/` | Tri Dao `fast_hadamard_transform` | BSD-3-Clause |

再分发要求：

- 保留原始版权和许可声明；
- 声明代码被修改过（HIP 移植、DCU 支持、bf16 处理、COCCL 适配层）——
  Apache-2.0 §4(b) 明确要求修改声明，已写在 [`NOTICE`](NOTICE)；
- MIT 与 BSD 声明在二进制分发时也必须随附。

如果分发预编译的 `libdietgpu.so` 或 `libsdp4bit.so`，请把 `LICENSES/` 和
`NOTICE` 放进同一个压缩包。

---

## Roadmap

- **v0.2** —— 待补充。
