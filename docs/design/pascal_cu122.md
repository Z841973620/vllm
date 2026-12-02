# Pascal / CUDA 12.2 移植记录

以本地 main 的 `0a52f3490ec518d453662ba92defe1639ebdfbf0` 为基线，在远端
`/data/build/vllm` 的 `cu122` 分支构建了 SM60 wheel。Qwen3.8-27B 已通过
四卡 FP16 eager 与 MTP3 服务验证，覆盖文本、工具调用、Responses 存储和视觉请求。

## 构建产物与环境

| 项目 | 本次使用的配置 |
| --- | --- |
| 硬件 | 4 × Tesla P100 SXM2 16 GB，SM60，NVLink，单 NUMA 节点 |
| 运行时 | CPython 3.10.12、Torch `2.13.0+cu122`、Triton 3.7.1 |
| 工具链 | CUDA 12.2、ptxas 12.2.140、GCC 11、CMake 3.31.10 |
| 发行版本 | `0.32.0+cu122.sm60`，Linux x86_64，CPython 3.10 |
| 架构核查 | `cuobjdump` 在核心扩展中找到 36 个 SM60 cubin，在 MoE 扩展中找到 7 个。两者均无 PTX。 |

产物位于 `/data/build/vllm/dist/vllm-0.32.0+cu122.sm60-cp310-cp310-linux_x86_64.whl`。
大小为 25,327,420 字节，SHA-256 为
`d3d9c609ea5b6d603ff6f829e8ed0fd7c9051fe6fd60fcf5deabb7f65305e21a`。
模型服务使用 Python 前端。SM61 已接入源码，本次 wheel 与实卡测试的架构均为 SM60。

### 复现构建

远端 `.venv` 通过 system site-packages 使用容器已有的 Torch 和配套库，
构建时保留了这些 CUDA 12.2 软件包。编译需要 Python 3.10 开发头文件和
`requirements/build/cuda.txt` 中的构建工具。远端脚本使用已准备好的
CUTLASS v4.7.1、Triton kernels v3.5.1 和固定提交的 FlashAttention 源码。

```bash
cd /data/build/vllm
export PATH="/root/.local/bin:$PATH"
export VIRTUAL_ENV="$PWD/.venv"
export CUDA_HOME=/usr/local/cuda-12.2
export TORCH_CUDA_ARCH_LIST=6.0
export VLLM_VERSION_OVERRIDE=0.32.0+cu122.sm60
export MAX_JOBS=4 NVCC_THREADS=1 CMAKE_BUILD_TYPE=Release
export VLLM_CUTLASS_SRC_DIR=/data/build/vllm-sm60-deps/cutlass
export VLLM_FLASH_ATTN_SRC_DIR=/data/build/vllm-sm60-deps/flash-attention
export TRITON_KERNELS_SRC_DIR=/data/build/vllm-sm60-deps/triton/python/triton_kernels/triton_kernels
bash tools/build_pascal_cu122.sh
```

远端构建日志为 `/data/build/vllm-build-sm60.log`。CUDA 12.2 的纯 Pascal 构建
使用 `requirements/pascal-cu122.txt`。本容器准备了 FlashInfer Python 0.7.0、
apache-tvm-ffi 和系统库 `libwebpdemux2`。依赖就绪后用以下命令安装 wheel，
可保留已有的 Torch、torchaudio 和 torchvision。

```bash
uv pip install --python .venv/bin/python --no-deps --reinstall \
  dist/vllm-0.32.0+cu122.sm60-cp310-cp310-linux_x86_64.whl
```

## 移植路径

两个目标检查点采用 GPTQ 算法，HF safetensors 中的实际格式为
compressed-tensors `pack-quantized`，对称 INT4、group size 128、静态 act-order。
推理使用 `--dtype half`，GDN recurrent state 保持 FP32。

- Dense WNA16 采用 ExLlama。小 M 走现有 HFMA2 点积，大 M 走反量化与 cuBLAS。
- 对称分组 INT4 MoE 通过原生 CUDA WNA16 执行。Pascal 的标量 FP16 原子加用
  32 位 CAS 保存相邻两个 half，读取和写回都显式按位转换。
  实卡测试曾发现旧写法将数值 128 写成原始位模式 128，修正后通过相邻正负累加检查。
- 普通因果分页注意力在 FP16、D256/512 时走 split-D prefill 和显式
  multiply-and-reduce decode，处理 GQA6 尾部、空请求行和页表尾块。
  Triton 的 pre-Volta PTX 改写处理内存序与 cache hint。
- SM60 wheel 包含视觉 RoPE 所需的 `layers/rotary.py`、`ops/triton/rotary.py`
  和许可证。这两个 Python/Triton 模块独立于 FA2/FA3 CUDA 扩展。
  [FlashAttention 源码版本](https://github.com/vllm-project/flash-attention/tree/9cd61de38763d712bb6ce56e2a02cc2bf718c89f/vllm_flash_attn)
- CUDA 12.2 下跳过 12.3 才提供的 fabric handle 查询。Python 3.10 下，
  使用 `Py_buffer` 的 `spinloop` 和 `fs_io_C` 使用 CPython 3.10 完整 ABI；
  核心及 MoE 扩展保留 `.abi3.so`。

Triton 兼容和大头注意力参考社区补丁 0003/0007。补丁 0006 中先累加
无符号权重、后减零点的 HFMA2 算法出现消减误差，未收入本分支。
在确定性 CPU 复现中，K=5120 时全零权重得到 −1.25，单个正权重
参考值 +0.031555 得到 −1.21875。
[社区补丁版本](https://github.com/qr0n/p100-vllm/tree/79788a036ac17edbd718bd272b12da11c1913ece/patches)

## 验证结果

| 检查 | 输入与结果 |
| --- | --- |
| CPU 权重布局 | 从两个检查点的 layer 0 gate/up/down 抽取 24 行，计 129,024 个 INT4 值，MoE 使用 expert 0。ExLlama shuffle、零点、MoE lane 顺序及 TP2/TP4 分片与独立解包结果一致。 |
| CPU 注意力 | NumPy 执行 72 个用例，覆盖 D256/512、六种本地 Q/KV 配置、滑窗、空行和混合请求，对 FP32 参考的最大绝对误差为 0.000939369。 |
| P100 dense | 27B 实际 gate/down 投影 one-hot 输入在 M=8/64 时精确匹配。随机输入 M=1/9/50/51 的最大相对 L2 误差为 0.003088。 |
| P100 MoE | 相邻 FP16 CAS 的 +512/−512 均精确匹配。随机权重、路由加权和专家掩码的最大相对 L2 误差为 0.000513。 |
| P100 分页注意力 | 6 个独立实卡用例覆盖 TP4 的 6Q/1KV、TP2 的 12Q/2KV、混合 prefill 和两种 decode，最大绝对误差为 0.000582。另测 262,143 个 KV token，重排页、NaN 尾部和 16 段归约的最大绝对误差为 0.000003674。 |
| P100 GDN 与卷积 | GDN Hk4/Hv12/D128 的 MTP3 候选输出/状态最大绝对误差为 0.000007615/0.000000120。两种 MTP3 卷积布局的输出最大绝对误差为 0.000977，缓存一致。 |
| P100 视觉 | 真实视觉 RoPE 形状 (2,127,4,72) 和 (2,2304,4,72) 均逐位匹配舍入到 FP16 的 FP32 参考。2304-token 视觉 SDPA 的采样最大绝对误差为 0.00003872。 |
| 27B 完整配置 | 最终 wheel，TP4、FP16、MTP3、262,144 上下文、最多 8 条活跃序列；热缓存启动和真实 HTTP 功能验证通过。 |
| 27B eager 服务 | TP4 eager，最大长度 8192、最多 2 条序列、每批最多 1024 token。健康检查与聊天请求均返回 HTTP 200。该聊天请求有 36 个输入 token 和 2 个输出 token。 |

Dense 与 MoE 的实卡记录分别见 `/data/build/vllm-sm60-dense-gpu.log` 和
`/data/build/vllm-sm60-moe-gpu.log`。服务记录见 `/data/build/qwen38-sm60-smoke3.log`，
聊天响应存于 `/data/build/qwen38-sm60-baseline.json`。
CPU 与原生量化的复现脚本位于 `tools/pascal/`。仓库另加入 12 个 GPU pytest 参数用例，
上表中的 6 个独立注意力实卡用例单独计数。

35B 模型的专家中间维为 512，TP4 的每片 128 与 group size 相容。
35B 完整模型推理仍待验证。27B 完整配置和真实长提示的实测范围见下文。

## 27B 启动配置

远端脚本使用模型目录 `/data/models/hf/Qwen3.8-27B-INT4-GPTQ`、TP4、FP16
和端口 8000。它将 `TRITON_PTXAS_PATH` 指向 CUDA 12.2 的 ptxas，启用前缀缓存、
分块 prefill、Qwen3 reasoning parser 和 `qwen3_coder` 工具调用解析器。
一次启动一个模式。

| 模式 | 最大上下文 | 每批 token 上限 | 每卡显存利用率 | 执行配置 |
| --- | ---: | ---: | ---: | --- |
| `smoke` | 8192 | 1024 | 0.90 | eager，最多 2 条活跃序列 |
| `full` | 262,144 | 8192 | 0.90 | 默认编译与 CUDA Graph，MTP3，最多 8 条活跃序列、16 个排队请求 |

`full` 额外启用请求级指标和 Responses 存储。启动命令如下。两个模式均可通过
环境变量 `GPU_MEMORY_UTILIZATION` 覆盖各自的默认值。

```bash
bash /data/build/start-qwen38-sm60.sh smoke
```

```bash
bash /data/build/start-qwen38-sm60.sh full
```

### 262,144-token 配置的 KV 容量

四次启动都使用 TP4、FP16 和 MTP3。目标长度 262,144 需要每卡 4.45 GiB 的
KV 缓存。下面列出引擎的容量检查结果；表内 token 容量为启动时估算，实际请求
单独验证。

| 启动 | 缓存状态 | 每批 token 上限 | 每卡显存利用率 | 每卡可用 KV | 结果与日志 |
| --- | --- | ---: | ---: | ---: | --- |
| 一 | 首次编译此配置 | 8192 | 0.90 | 3.37 GiB | 估算最多 196,000 token；容量检查终止。`/data/build/qwen38-sm60-full-8192.log` |
| 二 | 首次编译此批次配置 | 4096 | 0.90 | 3.49 GiB | 估算最多 203,200 token；容量检查终止。`/data/build/qwen38-sm60-full-4096-u90.log` |
| 三 | 复用 AOT 与 Triton 缓存 | 4096 | 0.97 | 7.29 GiB | 服务就绪，通过 HTTP 功能检查，见下节。`/data/build/qwen38-sm60-full-4096-u97.log` |
| 四 | 复用首次 8192 配置的缓存 | 8192 | 0.90 | 6.06 GiB | 最终 wheel 和脚本默认配置均通过服务验证。`/data/build/qwen38-sm60-full.log` |

前两次均完成模型与 MTP 编译和 CUDA Graph 捕获，每卡的图内存估计为 1.31 GiB；
将每批 token 上限从 8192 降至 4096 只增加约 0.12 GiB 可用 KV。
比较第二、三次，相同批次上限下可用 KV 增加约 3.80 GiB。按每卡 15.89 GiB 计算，
利用率从 0.90 提高到 0.97 只增加约 1.11 GiB 预算，其余约 2.68 GiB 来自
两次启动所测非 KV 峰值的差异。第三次复用了编译缓存，因此首次编译的容量结果
不能直接套用到热缓存启动。0.97 留给其他显存使用者的余量较小；
相同配置的冷缓存启动容量仍待验证。

第四次使用最终 wheel 与脚本默认值，在每批 8192 token、利用率 0.90 下
复用首次启动生成的 AOT、Triton 缓存，可用 KV 从 3.37 GiB 升至 6.06 GiB。
引擎分配了 356,913 个 token 的 KV，总长度 262,144 的请求估算并发为 1.36。
在本机复现时应保留编译缓存。换用空缓存或清理缓存后，首次启动的峰值可能使引擎
在 KV 容量检查时拒绝启动。

### 最终 wheel 的 HTTP 功能验证

第三次和第四次配置都通过以下 HTTP 检查。下表记录第四次的结果，使用最终 wheel、
每批最多 8192 token、显存利用率 0.90、3 个 MTP 推测 token 和 262,144 上下文配置。

| 请求 | 第四次实测结果 |
| --- | --- |
| 健康检查 | 容器内 `GET /health` 返回 HTTP 200。 |
| 两路并发聊天 | 英文算术返回 `323`，中文指令返回“测试通过”。 |
| 自动工具调用 | 模型发出 `get_weather` 调用，城市参数为 `Beijing`。 |
| 长提示记忆 | 在 12,034 个输入 token 中找回目标值 `7319`，此次请求用时 17.796 秒。 |
| Responses API | 创建并存储响应，再以返回的 ID 成功 GET 取回。 |
| 视觉聊天 | 红色图像得到 `Red`，HTTP 200，此次请求用时 0.381 秒。 |

文本与工具请求记录于 `/data/build/qwen38-sm60-full-validation.json`，视觉请求
记录于 `/data/build/qwen38-sm60-vision-validation.json`。
`/data/build/qwen38-sm60-metrics.txt` 记录到 12 次草稿、36 个草稿 token、
34 个被接受，说明推测解码参与了这批请求。该样本量仅用于功能验证。
第三次配置的文本、视觉及指标归档使用相同文件名前缀和 `-4096-u97` 后缀。
完整模型实测的最长输入为 12,034 token；262,143-token 的结果来自独立的分页注意力
算子测试。完整模型的 262,144-token 端到端请求仍待验证。

容器内的 `http://127.0.0.1:8000/health` 可访问。实测 Windows 端直连
`10.1.1.40:8000` 被拒绝，宿主机端口映射未调整。可在 Windows 端另开 SSH
本地转发，然后访问 `http://127.0.0.1:18000/health`。

```powershell
ssh -N -L 127.0.0.1:18000:127.0.0.1:8000 -p 2222 root@10.1.1.40
```

### 可选的 131,072 上下文命令

若需在 0.90 的显存预算下保留 MTP3，可将完整配置的上下文上限降为 131,072。
下面是独立启动命令，该组合尚待实卡服务验证。

```bash
cd /data/build
export CUDA_HOME=/usr/local/cuda-12.2
export TRITON_PTXAS_PATH="$CUDA_HOME/bin/ptxas"
export PATH="/data/build/vllm/.venv/bin:$CUDA_HOME/bin:/root/.local/bin:$PATH"
/data/build/vllm/.venv/bin/vllm serve /data/models/hf/Qwen3.8-27B-INT4-GPTQ \
  --served-model-name Qwen3.8-27B-INT4-GPTQ --tensor-parallel-size 4 --dtype half \
  --host 0.0.0.0 --port 8000 --gpu-memory-utilization 0.90 \
  --max-model-len 131072 --max-num-seqs 8 --max-num-queued-reqs 16 \
  --max-num-batched-tokens 4096 --enable-prefix-caching --enable-chunked-prefill \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --trust-remote-code --enable-per-request-metrics --enable-responses-store \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

## opt1：MTP decode 内核优化

本轮仍读取 INT4-GPTQ 的 compressed-tensors 权重。未转换 GGUF，也未改动本地仓库或模型。
原始 `0.32.0+cu122.sm60` 轮子保留在
`/data/build/releases/0.32.0+cu122.sm60/`。优化轮子的版本为
`0.32.0+cu122.sm60.opt1`，架构仍只编译 SM60。

### 内核改动及适用范围

- MTP 的 2–4 个验证 query 使用 KV 分段注意力，按真实 query 位置进行 causal mask。
  索引以 packed token 为单位，并处理 CUDA Graph 的空请求、padding 和无可见 key 的行。
  27B 的 6Q/1KV、D256 路径使用 2 warps、4-token KV tile；复用原先的
  64 行 × 16 段工作区，根据实际 query 数使用最多 64 段，不扩大工作区。
- GDN 的纯 MTP 路径直接读取卷积输出中的 Q/K/V 视图并写入预分配输出。
  在 SM60、FP16、TP 局部 Hk4/Hv12/D128 的已测布局上启用。
  接受长度、回滚状态、L2 归一化与 sigmoid gate 的语义保持不变。
- 新增原生 CUDA `_C.pascal_lm_head`，按 warp 连续读取一行词表权重，
  在多个输入 token 之间复用读取。乘积、局部累加和 warp 归约均使用 FP32，
  最后转换为 FP16。仅对 SM60、无 bias、未量化的连续
  `[62080,5120]` 权重和 M=1/2/4/8/16 启用，其余形状继续走原路径。
  相同读取设计的短 HFMA2 累加候选没有速度优势，误差更大，因此未采用。
- GPTQ 的直接计算路径不再申请未使用的完整 FP16 反量化矩阵。
  计算内核保持原版。尝试的分组 HFMA2 新核在
  `128 + 2^-10 - 128` 抵消输入上丢失小项；改为每个 packed word 转 FP32
  后，真实 gate/up 权重上比原核慢约 3%–4%，因此撤回该计算候选。

### 算子验证

下列计时使用一张 P100、真实 TP4 形状、CUDA Graph 重放；不代表整模型 token/s。

| 算子 | 输入 | 原路径 → 新路径 |
| --- | --- | --- |
| 分页注意力 | C1，QL4，4K KV，真实交错 K/V，页长 800 | 4.610 → 0.114 ms |
| 分页注意力 | C1，QL4，32K KV，同上 | 33.118 → 0.711 ms |
| 分页注意力 | C2，QL4，32K KV，同上 | 33.218 → 1.352 ms |
| 分页注意力 | C4，QL4，32K KV，同上 | 33.224 → 2.642 ms |
| GDN 重排、递推、写回 | C1，QL4，FP32 状态 | 29.033 → 10.794 µs |
| GDN 重排、递推、写回 | C4，QL4，FP32 状态 | 53.008 → 33.316 µs |
| LM head | 真权重，M1 | 1.704 → 1.064 ms |
| LM head | 真权重，M2 | 5.593 → 1.082 ms |
| LM head | 真权重，M4 | 5.518 → 1.252 ms |
| LM head | 真权重，M8 | 5.648 → 2.220 ms |
| LM head | 真权重，M16 | 5.642 → 4.163 ms |

注意力六组完整对照的最大绝对误差为 4.475e-5，并通过 17 项 GPU 回归，
包括真实交错 K/V、重排页、空序列和 CUDA Graph 重放修改元数据。
GDN 七组独立参考检查中，新旧 FP16 输出最大差为 3.82e-6，FP32 状态为 1.20e-7。
LM head 对每个样本的全部 62,080 个输出列使用独立 CPU FP32 参考，
相对 L2 误差约 2.08e-4，最大绝对误差不超过 0.00387，
已测样本 top-1 一致。公开算子还覆盖错形状、错 dtype、非连续输入、
未对齐连续视图、FakeTensor、torch.compile 和 CUDA Graph。

重现入口位于 `benchmarks/kernels/benchmark_pascal_mtp_attention.py`、
`benchmark_pascal_lm_head.py` 和 `benchmark_pascal_gptq.py`。
实测及候选取舍记录位于远端 `/data/build/pascal-opt-results/`、
`/data/build/pascal-lmhead/` 和 `/data/build/gptq-sm60/`。

### 整模型 profile 的原始瓶颈

相同 TP4、MTP3 配置的原版轮子，各采集 5 个稳定 decode step。
rank 0 的 4K trace 中，原串行 split-D 注意力占 GPU kernel 总时间的
64.70%；32K 为 92.91%。相同 5 步中，target 与 draft 的 LM head 合计约
52.2 ms。trace 与汇总分别在 `/data/build/pascal-profile-baseline/` 和
`/data/build/pascal-profile-baseline-summary.jsonl`。
这些占比是 kernel 累计时长，不包含全部主机间隙，不能直接当作端到端提速。

优化轮子首次冷启动完成了编译和 CUDA Graph 捕获，但内存 profiler 给出
3.23 GiB KV 预算，低于 262,144 长度所需的 4.45 GiB，因容量检查退出。
日志保留在 `/data/build/qwen38-opt1-profile-cold.log`。

热缓存重启使用完全相同的服务参数，AOT 编译加载约 1.36 秒；引擎初始化总计约
104 秒。每卡 KV 预算为 5.90 GiB，实际 CUDA Graph 内存约 0.47 GiB，
通过了 262,144 最大上下文的容量检查。该容量检查不等于完整长度请求的实测。

功能复测通过算术、中文指令、自动工具调用、12,034-token 检索和 Responses 存取。
另一个自然思考数学题使用 90-token 输入，原版与 opt1 生成完全相同的 838-token
文本，MTP 接受率均为 71.9497%；流式实测 decode 为 59.960 → 93.958 token/s。
此项是短输入补充样例，不能用于比较用户提供的 5,582-token llama.cpp 请求。
对照证据为 `/data/build/pascal-opt-results/math-ab-comparison.json`。

### 单并发第一轮服务结果与后续范围

用户要求先集中优化单并发，原三轮多并发矩阵在首轮中止。
已完成的单并发固定提示结果如下，均为单次正式测量，不能称为三轮中位数。
每个 decode 请求输出 256 个 token；计数使用 SSE 的实际 token 增量，
PP 使用不命中的独立缓存盐，decode 复用相同盐。

| 输入长度 | 原版 decode 三轮中位 | opt1 decode 单次 | opt1 prefill 单次 |
| --- | ---: | ---: | ---: |
| 4096 | 22.518 | 66.062 | 813.543 |
| 32768 | 3.798 | 44.378 | 458.347 |

单位均为 token/s。该固定工程记录提示与自然思考数学题分别统计。
原始 opt1 数据为
`/data/build/bench-sm60-context/20261202T191737Z-raw.jsonl`；
独立计数审计见
`/data/build/pascal-opt-results/opt1-independent-benchmark-audit.json`。
后续多并发比较应待单并发达到预期后进行。

实际 opt1 C1 trace 的四个 rank 均观察到每五步 5 次
`gp100_lm_head<4>` 和 15 次 `gp100_lm_head<1>`。
按各 rank 独立统计后取四卡中位，4K 五步 GPU kernel 时间跨度
582.36 → 197.71 ms，32K 为 3076.06 → 264.85 ms；
其中 attention 含归约为 360.10 → 14.92 ms 与 2840.65 → 82.41 ms。
此处时间跨度与主机事件等待重叠，不能相加。

35B MoE 的本地文件只做读取核验，尚未复制到远端或进行整模性能验收。
其 TP4 注意力为 4Q/1KV，MTP 专家没有量化，不能把本节 dense 结果外推到该模型。
