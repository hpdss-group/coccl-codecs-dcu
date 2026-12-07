# 接进集合通信：dietgpu 侧要提供什么

> 面向：要写 RCCL/COCCL 压缩插件（`ncclCompressor_t`）或做对应框架改动的人。
>
> 定位：**本文只讲 dietgpu 这一侧**。框架侧（`src/misc/coccl/compress.cc`、
> 各 `coccl_*` 原语、`ncclAllToAllv`）的改动属于另一个仓库，接口契约在
> 第 4 节给全。

---

## 1. 一句话

dietgpu 是**变长**（无损熵编码）压缩器，框架按**定长**（`compChunkCount`
标量）设计。要让两者对上，dietgpu 侧只需要提供三样东西，已经在本仓库
`dietgpu/interface/` 里：

| 需要什么 | 为什么 | 在哪 |
|---|---|---|
| 一次压多个 chunk，并回传每个 chunk 的真实字节数 | 框架要拿这个数组跨 rank 求 max | `dietgpu_compress_v` 的 `out_chunk_bytes_dev` |
| 把 archive 落进固定 stride 的槽位（或任意指针） | 定长网络需要等距行 | 同一个函数的 `out_chunk_ptr` / `out_base + out_stride` |
| 解压"行比 archive 长"的输入 | 接收端看到的每行都有 padding | `dietgpu_decompress_v`（按 archive 头解码，不看行长） |

**没有其他东西了。** 协商、padding、`AllToAllv`、`AllGatherv` 都是框架的事。

---

## 2. 为什么可以这么薄

三件事在 dietgpu 内部本来就是对的：

1. **archive 自描述**：每行开头是 16 字节 `GpuFloatHeader`，紧跟着
   `ANSCoalescedHeader`（`numBlocks` / `totalUncompressedWords` /
   `totalCompressedWords`）。`ansDecodeKernel` 只按头里的数字读，**从不拿
   "输入行有多长"做校验或寻址**（`ans/GpuANSDecode.cuh:315-327`）。所以行尾
   多出来的 padding 永远不会被读到，也不需要清零。
2. **每 chunk 独立编码**：`floatCompress` 的 batch 语义就是"互不相关的问题"，
   天然返回每个成员的压缩后大小（`outSize_dev`）。
3. **输出行内对齐规则固定**：`compRowStride = roundUp(maxSize, sizeof(uint4))`，
   每行从 16 字节边界开始。所以只要 **stride 是 16 的倍数**，行的物理布局
   和"连续摆放"时完全一致。

---

## 3. API 速查

头文件 `dietgpu/interface/DietGpuCodec.h`，纯 C ABI，不依赖 torch / NCCL。

```c
// 配置
void   dietgpu_config_init(dietgpu_config*, dietgpu_dtype);
int    dietgpu_config_set_file(dietgpu_config*, const char* path);  // 读 YAML
// 尺寸
size_t dietgpu_element_bytes(dietgpu_dtype);
size_t dietgpu_max_compressed_bytes(dietgpu_dtype, size_t num_elems);  // 上界
size_t dietgpu_round_up_stride(size_t bytes);                          // → 16 的倍数
// 工作区（一次性）
dietgpu_workspace* dietgpu_workspace_create(int device, size_t bytes);
void   dietgpu_workspace_destroy(dietgpu_workspace*);
// 编解码
int dietgpu_compress_v(ws, cfg, in, in_chunk_elems,
                       out_chunk_ptrs,      // 非 NULL：各 chunk 任意落点
                       out_base, out_stride,// out_chunk_ptrs==NULL 时用这个
                       out_chunk_bytes,     // host，可选（会同步）
                       out_chunk_bytes_dev, // device uint32_t，可选（不同步）
                       num_chunks, stream);
int dietgpu_decompress_v(ws, cfg, in_chunk_ptrs, out, out_chunk_elems,
                         num_chunks, stream);
```

约定：

- **尺寸单位是元素**（f16/bf16 → 2 B，f32 → 4 B），和 `floatCompress` 一致。
- **`in` 是连续的**，chunk 之间没有空隙；每个 chunk 的起点由前缀和决定。
- **`out_stride` 必须是 16 的倍数**，`out_base` 与每个 `out_chunk_ptrs[i]`
  必须 16 字节对齐（`GpuFloatHeader` 是 `__align__(16)`，按结构体整体读写）。
- 传 `out_chunk_bytes = NULL` 走**不同步**路径：尺寸只留在 device 上，适合
  直接参与 all-reduce(max)。
- 传 `out_chunk_bytes != NULL` 会做一次 D2H + `cudaStreamSynchronize`。

⚠️ **`out_stride` 不做越界保护**：codec 写满一个 archive 之后才知道它超了
槽位，此时邻居已经被踩。只有当你确认 stride 是上界（例如
`dietgpu_max_compressed_bytes()`，或输入与上一轮完全相同）时才用 stride
路径；否则请压到 scratch 再逐行拷进槽位。详见头文件里的 SAFETY 段。

---

## 4. 框架侧契约（另一个仓库要做的事）

### 4.1 回调映射

```cpp
// compress：定长插件（sdp4bit）继续用原来的签名。
// 变长插件新增一个可选入口；框架按"有没有实现"分派，
// 和现有 decompReduce == nullptr 走 fallback 是同一个模式。
cudaError_t (*compressVar)(
    const void* orgbuff, void** compbuff,
    const size_t orgChunkCount, ncclDataType_t orgDatatype,
    size_t* compChunkSizes,        // 出参：每个 chunk 的字节数（host，numChunks 个）
    ncclDataType_t* compDatatype,
    const size_t numChunks, void* config,
    cudaMemPool_t compMemPool, hipStream_t stream);
```

对应的实现体（dietgpu 侧）只有几十行：

```cpp
// 插件 .cu（框架仓库内）
static cudaError_t launchCompressVar(
    const void* in, void** out, size_t orgChunkCount, ncclDataType_t dt,
    size_t* sizes, ncclDataType_t* outDt, size_t numChunks, void* cfg,
    cudaMemPool_t, hipStream_t stream) {
  auto& c = *static_cast<PluginCtx*>(cfg);
  // NOTE: orgChunkCount is the *per-chunk* element count, not the total.
  // Callers pass count/nRanks (see coccl_allreduce.cc:35) and the batch is
  // numChunks consecutive chunks, so the buffer is numChunks*orgChunkCount.
  std::vector<uint64_t> elems(numChunks, orgChunkCount);
  if (dietgpu_compress_v(c.ws, &c.cfg, in, elems.data(),
                         (void* const*)out, nullptr, 0,
                         /*host*/ nullptr, /*dev*/ c.sizesDev,
                         (int32_t)numChunks, stream) != DIETGPU_OK)
    return cudaErrorInvalidValue;
  // 尺寸还在 device 上；协商时由框架 all-reduce(max) 后再取回。
  return cudaSuccess;
}
```

### 4.2 第一跳的协商（推荐形态）

每个 rank 压自己那 `numChunks = nRanks` 个（发给各 peer 的）分片，得到
`size_t sizes[nRanks]`。要让所有 rank、所有 peer 用同一个 stride：

```
1. cudaMemcpyAsync(sizesDev, ...) 已经在 compress 里做完（不同步）
2. ncclAllReduce(sizesDev, maxDev, numChunks, ncclUint32, ncclMax)   // device 数组
3. 本地 max(maxDev[0..numChunks)) -> 4 字节 D2H -> S
4. S = dietgpu_round_up_stride(S)
5. 每行的 archive 从 scratch 拷到 i*S（或直接按 S 重压，见 §3 的 SAFETY）
6. 之后所有原语的算术完全不变：还是 S 字节/行
```

第 2 步的 element-wise max 在每个 rank 上结果相同，所以第 3 步本地求 max 就行，
不需要第二次集合通信。这一步的延迟是几十微秒量级，可以和第 i−1 层的传输重叠
（把协商挂在上一层的 stream 上）。

**缓存 S**：连续多次迭代的数据形状相同，`S` 通常不变。可以把 S 存下来跳过
§4.2 的 1–3 步，但仍要（a）每轮检查"有没有 chunk 超了 S"——用
`max(sizesDev) <= S` 的 device flag 并进已有的 collective；(b) 拷贝不能省。

### 4.3 解压侧：不需要改

```cpp
// 接收端：每行 S 字节，第 i 行在 base + i*S
std::vector<const void*> rows(n);
for (int i = 0; i < n; ++i) rows[i] = (const uint8_t*)recv + i * S;
dietgpu_decompress_v(ws, &cfg, rows.data(), out, outElems, n, stream);
```

`outElems` 就是原始 chunk 的元素数（框架本来就知道）。输入行长度根本不传，
因为解码器从 archive 头里读。这就是为什么 B 方案解压零改动。

### 4.4 第二跳（`decompReduceComp`）

形状完全一样：解压 → 本地 reduce → 再压成 `nRanks` 个分片 → 再协商一次
`S2` → `AllGather`。仍然不需要动原语里的任何尺寸算术。

---

## 5. 约束清单（接之前逐条确认）

| 约束 | 值 / 做法 |
|---|---|
| stride 对齐 | 16 的倍数，`dietgpu_round_up_stride()` |
| 行首地址对齐 | 16 B；池分配一般 256 B，够 |
| chunk 元素数 | 任意；不是 8 的倍数时走 `SplitFloatNonAligned`，正确但慢 |
| chunk 太小 | < 512 KiB 时头部开销（≈544 B + 12 B/block）占比变高，建议沿用框架的 4 MiB 门槛 |
| `use_checksum` | 默认关：每行解压要多一次 kernel + host 同步 |
| 临时显存 | workspace 默认 64 MiB；大 chunk 建议 256 MiB |
| scratch | `numChunks × dietgpu_max_compressed_bytes()`，和打包缓冲并存 |
| `decompReduce` / `decompReduceComp` | 不实现，交给框架的 `decompress + ncclReduceChunk` fallback |
| `parseConfig` | `dietgpu_config_set_file()`，未知 key 忽略（共享 YAML） |

---

## 6. 还没做的

- **SendRecv**：没有集合通信用来协商，需要"先发 4 字节长度"的两次消息。
- **AllGather 的变长版本**：框架里没有 `ncclAllGatherv`，要么自己写 P2P
  gather，要么继续用定长（padding）。
- **有界写入**：如果将来给 codec 加一个 "输出容量" 参数，超限时逐 block 退回
  raw，那么 §3 的 stride 路径就能在任意 S 下安全使用，B 方案的拷贝也就省了。
  这是目前唯一能真正消除拷贝的 codec 侧改动，代价是编码器多一次判断。
