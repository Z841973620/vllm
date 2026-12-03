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

## opt2：单并发 decode 专项

沿用 opt1 的 INT4-GPTQ 加载、MTP3 和 TP4；仍只生成 SM60 cubin。
本轮不继续多并发矩阵。

### 计算路径

- 单请求、QL1 的 6Q/1KV、D256 注意力改为每 CTA 两个 query head、
  两个 warp、8-token tile 和 128 个 KV 分段。
- 单请求、QL4 新增原生 CUDA `_C.pascal_mtp_attention`。
  每个 warp 计算一个 query，在六个 query head 间复用 K/V，使用
  16-token tile 和 128 段。QK、softmax、PV 及跨段归约均为 FP32。
  只在已验证的 SM60、FP16、causal、page800 布局启用，
  其余情况保留原分派。未对齐指针或 stride 使用原生核内部的标量读取。
  复用已有工作区，不扩大 KV cache 或 attention scratch。
  256 段候选在两轮独立 32K 算子测量中均比 128 段慢约 34%，因此未选用。
- 新增 `_C.pascal_fp16_projection`，按具体层前缀与 TP4 形状选择
  MTP 的 FC、QKV、O、gate/up、down 投影，以及 GDN 的 BA 小投影。
  MTP 使用 M1/M4，BA 使用 M4；M 由原生算子内部判断，其他行数回退
  ATen matmul，保留动态图。沿用 LM head 的权重复用与 FP32 累加；
  bias、batch-invariant、其他形状和其他 GPU 不启用此分派。
- GPTQ 仅对 M4/K1536/N5120、INT4、group128 的输出投影增加窄路径。
  对每个八元素 packed word 使用 half2，随即转换为 FP32 累加，
  避免跨多个 word 的 FP16 抵消误差。v1/v2 零点格式均覆盖。
- 四张全互联 SM60 的 FP16 custom all-reduce，在 5120 与 20480 元素
  时分别采用 64 与 128 线程。保留原算法、FP32 求和顺序和 IPC 屏障；
  其他元素数、设备和拓扑保留原配置。

### 算子结果与验证

以下是同设备 CUDA Graph 算子测量，不等于整模型收益。

| 路径 | 条件 | opt1 → opt2 |
| --- | --- | ---: |
| Attention，含归约 | C1/QL1，4K | 252.26 → 45.52 µs |
| Attention，含归约 | C1/QL4，4K | 111.97 → 98.03 µs |
| Attention，含归约 | C1/QL1，32K | 1927.65 → 210.62 µs |
| Attention，含归约 | C1/QL4，32K | 725.01 → 419.90 µs |
| MTP 五类投影和 48 个 BA | 真实 TP0/TP3 权重，按每步调用数汇总 | 4.30–4.34 → 1.44–1.45 ms |
| GPTQ 输出投影 | 八层真实权重轮换 | 24.9405 → 22.668 µs |
| Custom all-reduce | 四卡，M1×5120 | 约 6.85 → 5.10 µs |
| Custom all-reduce | 四卡，M4×5120 | 约 9.05 → 7.66 µs |

GPTQ 同一热权重连续调用为 21.9055 → 21.854 µs，基本不变；
轮换结果按每步 64 次调用估算仅节省约 0.145 ms，不应夸大为整模大幅提速。
FP16 小投影按实际调用形状汇总约节省 2.87–2.89 ms/step；
服务 trace 已确认这些分派实际生效。

注意力通过 67 组 CUDA Graph 边界检查、20 项 GPU pytest、
72 项 CPU 索引检查；正式安装包的 20 项 pytest 也全部通过。
原生 partial、softmax 分母和 FakeTensor 路径均有检查。
小投影正式安装包通过六项回归，覆盖独立 FP32 参考、CUDA Graph 重放、
M7 回退、动态 M4/M7 单次编译、偏移视图和 bias/前缀分派。
归约使用实际四卡 IPC 与公开算子检查，图重放时修改输入后所有 rank 结果一致。

算子证据位于 `/data/build/pascal-opt-results/`、
`/data/build/pascal-fp16-linear/` 和 `/data/build/pascal-ar-probe/`。

### 启动缓存与上下文口径

opt2 首次冷启动也因 KV 预算估算为 3.23 GiB 而退出，日志保留为
`/data/build/qwen38-opt2-profile-cold.log`。它已完成本版本的 GDN 调优。
vLLM 的 AOT 缓存键包含包版本；版本变化也会改变默认 Triton 缓存目录，
即使内核调优键相同仍重新调优。后续在相同 P100、Triton 3.7.1、
CUDA 12.2.140 和 Pascal PTX 补丁下，可在启动前显式设置持久
`TRITON_CACHE_DIR`；不要在运行中改动缓存。本轮未以此改变测量配置。

用户提供的数学题为“若曲线 y=e^x+x 在点 (0,1) 处的切线也是曲线
y=ln(x+1)+a 的切线，求 a 的值”，正确结果为 a=ln2。
直接请求包含 90 个输入 token；llama.cpp 日志包含 5,582 个输入 token。
用户说明两者通过 Open WebUI 使用，额外部分可能来自其默认提示词；
未取得完整 HTTP 请求，因此不将两者视为严格同上下文对照。

### opt2 服务 trace

补齐 GPTQ 非对齐视图保护前的 wheel（SHA256 前缀
`c9ea4dda`）采集了八份真实服务 trace，每档上下文、每个 rank 均为五步。
四个 rank 每卡命中 85 次原生 QL4 注意力和 10 次分组 QL1 注意力；
FP16 投影每卡为 240 次 BA、50 次 MTP M1、25 次 MTP M4。

下表先按每个 rank 独立求和，再取四卡中位；单位 ms/五步。
各分类和中位数不能跨行直接相加作为端到端耗时。

| 路径 | 4K opt1 → opt2 | 32K opt1 → opt2 |
| --- | ---: | ---: |
| 首个 kernel 开始至最后 kernel 结束 | 197.71 → 168.31 | 264.85 → 194.37 |
| Attention，含分段归约 | 14.92 → 10.37 | 82.41 → 39.37 |
| MTP 与 BA 的 FP16 投影 | 23.22 → 7.92 | 23.35 → 7.90 |
| GPTQ，含清零与归约 | 63.14 → 64.24 | 64.79 → 64.29 |
| LM head | 22.26 → 22.26 | 22.26 → 22.27 |
| Custom all-reduce | 25.31 → 22.12 | 28.15 → 20.67 |

GPTQ 整组没有一致提速，不能将微基准的 1.10 倍推广到所有量化层。
四卡归约耗时还包含 rank 到达时差，不能全部归因于线程数。
原始 trace 与分类结果位于 `/data/build/pascal-profile-opt2/` 和
`/data/build/pascal-opt-results/opt2-profile-summary.json`。

源码复核另外发现：连续 Tensor 的地址未必满足新核的 16 字节向量读取对齐。
最终轮子对该特化形状补充对齐判断：偏移激活回旧核，偏移权重先 clone 对齐再回旧核。
此保护仅针对上述窄分派，不宣称为其他旧 GPTQ 形状补齐所有非对齐支持。
正常模型分配不增加 clone。回归覆盖两种偏移输入及修改底层数据后的 CUDA Graph 重放；
最终产物的回归日志与服务验收单独保存，不与修复前 wheel 混用。

### opt2 最终安装包验收

最终 wheel 为 `0.32.0+cu122.sm60.opt2`，SHA256：
`9ba75505f031ec49bed53f87377ef7998cda62d273879434608d240deb89bef6`。
含 38 个 SM60 cubin，无 PTX；安装后的扩展和修改过的 Python 路由已与 wheel 对照。
该安装包通过 8 项 GPTQ 回归和 26 项注意力/小投影回归，共 34 项。
功能复测再次通过算术、中文、自动工具调用、12,034-token 检索和 Responses 存取。

最终服务重新启动，正式测试期间未调用 profiler；参数仍为 TP4、FP16、MTP3、
max_model_len=262144、max_num_seqs=8、max_num_batched_tokens=8192。
每档一次预热后正式测三轮，下表均为中位数，单位 token/s。

| 输入 token | 原版 PP | opt2 PP | 原版 decode | opt2 decode | opt2 decode 范围 | opt2 MTP 接受率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 727.599 | 823.901 | 22.518 | 85.268 | 84.498–85.775 | 50.98% |
| 32768 | 459.557 | 462.461 | 3.798 | 69.483 | 69.007–69.535 | 53.54% |

PP 使用每次独立缓存盐，全部缓存命中为零。decode 重放相同盐，4K/32K
分别命中 3200/31200 个输入 token；剩余 896/1568 个 token 的重算计入 TTFT，
不计入 decode 时间窗。每次实际输出 256 token，decode 使用首、末 SSE 之间
255 个实际输出 token 的时间，不将被拒绝的草稿计入输出。

4096-token 三轮输出彼此一致，其中 3/3 与原版单并发输出文本完全相同。
32768-token 三轮输出彼此一致，其中 0/3 与原版单并发输出文本完全相同。
这不是逐位等价承诺；内核通过独立 FP32 数值检查，服务输出通过上述功能检查。
32K 的 MTP 接受率也有变化，因此端到端速度变化不能全部解释为单步 kernel 提速。

用户数学题的最终补充测量如下；输入均为 90 token，不附加猜测的 Open WebUI 系统内容。

| 温度 / top-p / top-k | 输出 token | decode token/s | MTP 接受率 |
| --- | ---: | ---: | ---: |
| 0.6 / 0.95 / 20 | 838 | 110.241 | 71.95% |
| 1.0 / 0.95 / 20 | 839 | 100.394 | 61.79% |

两次均得到 a=ln2。温度 0.6 的最终 838-token 输出与原版逐字相同，
该相同短输入样例的 decode 从原版 59.960 提升至 110.241 token/s。
温度 1.0 输出 839 token；修复前自然输出样例曾出现不同长度，因此仍需区分输入、输出和采样设置。

最终原始记录与汇总：
`/data/build/bench-sm60-context/20261202T201723Z-raw.jsonl`、
`/data/build/bench-sm60-context/20261202T201723Z-summary.json`。
独立审计：`/data/build/pascal-opt-results/opt2-independent-benchmark-audit-final.json`。
修复前的三轮和 trace 另存，未纳入本表。最终服务仍运行；完整 262K 请求、
SM61、35B MoE 与多并发性能仍未验收。

## opt3 长 prefill 注意力

### opt2 的无缓存基线

Qwen3.8-27B、TP4、单请求，分别输入 4,096 和 32,768 个全新 token，
输出上限为一个 token。下表先在每个 rank 上计算，再取四卡中位数。
占比的分母是该 rank 的 CUDA kernel 耗时之和。四个 rank 并行执行。

| opt2 prefill 指标 | 4K | 32K |
| --- | ---: | ---: |
| 分页 prefill attention 耗时 | 0.670 s | 38.506 s |
| 分页 prefill attention 占比 | 13.42% | 54.38% |
| GPTQ GEMM 占比 | 55.83% | 29.66% |
| GPTQ 权重重构占比 | 1.85% | 0.33% |
| GDN 卷积与状态更新占比 | 19.52% | 10.90% |

32K 时，分页 attention 占了一半以上的 kernel 时间。4K 时，GPTQ GEMM
占比最大，因此同一项 attention 优化对两档上下文的整模影响会不同。
汇总见 `/data/build/pascal-prefill-results/opt2-prefill-profile-summary.json`。

正式对照保留了 opt2 各 TP rank 独立选择的 GDN 调优配置。首次 opt3 预热共享了 rank 0
的 Triton 缓存，而四个 rank 的六项调优结果中有五项在部分卡上选择了不同的 warp 数
或流水级数。此次预热记录已归档至 `discarded-shared-cache-warmup/`，正式统计排除该轮。
停止所有 worker 后，按 rank 将 opt2 缓存复制到 opt3 默认 AOT 缓存的对应目录，
移除启动脚本的 `TRITON_CACHE_DIR` 覆盖后重启。每个 rank 的六个
`.autotune.json` 均与来源文件逐字节相同，24 对文件的路径和 SHA256 记录在
`/data/build/pascal-prefill-results/opt3-per-rank-cache-copy.json`。

### 原生 FP32 计算与分派

`_C.pascal_prefill_attention` 把查询和分页 KV 读入 FP32 临时区，按最多
1,024 个 query token 和 1,024 个 key token 分块。每块用 cuBLAS SGEMM 计算
QK 和 PV。在线 softmax 按行维护最大值、分母和输出累加值，遇到新的行最大值时
先缩放旧分母与旧累加值。最后一个 KV 块才归一化并写回 FP16。
算子的显式 FP32 临时区最多为每次调用 68.07 MiB，随两维 tile 大小分配。

原生分派要求 SM60、二维 causal prefill、batch 中一个序列、6 个 query head、
1 个 KV head、head 维度 256、FP16 Q/K/V/输出，以及每页 800 个 token。
调度器给出的 query 长度上界须在 128–8,192，KV 长度上界至多 32,768。
代码还检查 head 内步幅、页表宽度和 int32 元数据，并沿用外层针对滑窗、sinks、
logit softcap、跨模态前缀、量化 KV、batch-invariant 等设置的分派约束。

这里的单序列指**本次调度批内的序列数**。一个批内包含多条序列时，继续使用之前的注意力实现。
即使客户端并发为 2 或 4，调度器仍可能把某个长 prefill chunk 单独成批。
因此实际走哪条路径取决于当步的批组成。32,768 是新算子的分派上限，
更长上下文和使用 262,144 上界的图捕获继续走原有路径。

CUDA Graph 重放时，内核从设备读取实际长度、query 起止位置及页表。
单条序列内第 `j` 个 query 可访问的最后一个 key 为 `实际 KV 长度 − 实际 query 长度 + j`
（从零计数）。读到有效长度以外的 KV 页槽时填零，输出只写有效 query 行。
cuBLAS 使用当前流，调用期间切换至主机标量指针模式，离开后恢复调用者原有模式。

### 候选对比与验证

在 P100 的单层算子对比中，`Q=896/KV=4096` 的原 split-D 与 FP32 cuBLAS 原型分别为
16.46 和 3.53 ms，`Q=7200/KV=31200` 分别为 834.33 和 188.13 ms。
另一次独立测量中，将 Q 驻留在寄存器的 FP32 Triton 候选在后一形状为 691.44 ms。
全 half2 候选为 331.33 ms，其相对 FP32 参考的 L2 误差升至 0.00458。
同形状的生产 CUDA 算子为 188.70 ms，采样行相对 L2 误差为 0.000206。
这些时间使用 CUDA event 在单个 TP rank 上测得。原始记录见
`/data/build/pascal-prefill-native/production_shapes.jsonl`、
`/data/build/pascal-prefill-native/actual_final.jsonl` 和
`/data/build/pascal-prefill-triton/ends.log`。

安装包通过 22 项 Pascal 注意力回归。覆盖场景包括修改有效长度与页表后的图重放、
尾页 NaN、跨越 1,024 边界的 query/KV、保持输出填充区，以及 FakeTensor 的原地写入契约。
非默认流上另行验证了 cuBLAS 设备标量指针模式的恢复及输出值。
日志位于 `/data/build/pascal-prefill-results/opt3-installed-attention-pytest.log`
和 `/data/build/pascal-prefill-results/opt3-installed-pointer-mode.log`。

从仓库根目录运行以下微基准。它使用 opt2 服务 trace 中实际出现的七个
`(query 长度, KV 长度)` 组合。4K 为 `(3200, 3200)`、`(896, 4096)`，
32K 为 `(8000, 8000)`、`(8000, 16000)`、`(8000, 24000)`、
`(7200, 31200)`、`(1568, 32768)`。每个 chunk 在每个 rank 上有 17 次分页注意力调用。
脚本直接比较原 split-D 和原生算子，独立重排 KV 页并分批计算所有 query 的 FP32 参考，
逐项输出 CUDA event 时间、CUDA Graph 重放时间、额外峰值分配和数值误差。

```bash
uv run --no-project .venv/bin/python benchmarks/kernels/benchmark_pascal_prefill_attention.py \
    --contexts 4096 32768 --repeats 5 --reference-query-chunk 32
```

### opt3 服务验收

以下六档均使用同一版本的 Qwen3.8-27B INT4-GPTQ、4×P100 TP4、MTP3 和 FP16 KV。
每档正式运行三轮，表内为中位数（最小值–最大值）。PP、TG 的单位为 token/s。
PP 使用独立缓存盐值，按所有未缓存输入 token 数除以首个请求发起到最后一个首 token
到达的时间计算。TG 在重放相同前缀后各生成 256 个 token，只计所有序列同时解码的窗口。
每序列 TG 为该窗口总吞吐除以并发数。MTP 接受率取解码请求期间接受与草拟 token 的计数差额之比。

| 输入 | 并发 | PP 总吞吐 | TG 总吞吐 | 每序列 TG | MTP 接受率（%） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K | 1 | 902.08（868.11–905.41） | 86.48（85.85–86.50） | 86.48（85.85–86.50） | 51.0（51.0–51.0） |
| 4K | 2 | 902.98（902.35–903.95） | 120.19（119.96–120.29） | 60.10（59.98–60.14） | 51.4（51.0–51.4） |
| 4K | 4 | 892.83（892.36–892.93） | 166.40（166.37–166.72） | 41.60（41.59–41.68） | 50.8（50.7–51.2） |
| 32K | 1 | 787.99（787.59–788.63） | 65.65（65.45–65.85） | 65.65（65.45–65.85） | 43.8（43.8–43.8） |
| 32K | 2 | 670.70（670.56–670.91） | 73.18（72.64–77.17） | 36.59（36.32–38.58） | 49.6（49.3–54.0） |
| 32K | 4 | 678.19（678.07–678.28） | 93.47（92.95–96.03） | 23.37（23.24–24.01） | 52.0（51.8–54.5） |

与 opt2 最终包的单并发中位数相比，4K prefill 从 823.90 升至 902.08（+9.49%），
32K 从 462.46 升至 787.99（+70.39%）。4K 解码从 85.27 升至 86.48（+1.42%），
两版生成文本相同，MTP 接受率均为 50.98%。32K 解码从 69.48 降至 65.65（−5.51%）。
该档两版的生成文本不同，MTP 接受率从 53.54% 降至 43.84%，少了 9.69 个百分点。
opt3 沿用 opt2 的解码内核，实际解码吞吐仍随生成轨迹与草稿接受情况变化。

独立无缓存 C1 服务 profile 按 rank 汇总后取四卡中位。4K 每个 rank 调用原生 prefill
算子 34 次，32K 为 85 次；两份单并发请求均未调用原 split-D prefill 核。

| 每个请求的 GPU 指标 | 4K opt2 → opt3 | 32K opt2 → opt3 |
| --- | ---: | ---: |
| 分页 prefill attention，含原生算子内部 SGEMM | 669.70 → 167.70 ms（3.99 倍） | 38,506.05 → 8,772.95 ms（4.39 倍） |
| 首个至末个 GPU kernel 的时间跨度 | 5.054 → 4.558 s | 71.098 → 41.625 s |

在各 rank 独立恢复 opt2 缓存的条件下，32K 的 GDN 卷积与状态内核合计
7.7151 → 7.7185 s（+0.04%），GPTQ GEMM 为 21.0112 → 21.0081 s（−0.01%）。
profile 来自单独的仪器化请求，表内 HTTP 吞吐来自正式三轮。C2/C4 的吞吐覆盖服务调度，
本次服务 profile 只核实了 C1 的内核分派。

安装包还用上述仓库微基准复跑全部七个 chunk，每个算子每档计时三次，所有 query 均通过分块
FP32 参考校验。例如 `Q=7200/KV=31200` 时，原 split-D 与原生算子的 eager CUDA event
中位数为 835.67 和 190.56 ms，图重放为 835.10 和 186.35 ms。
该档原生输出的相对 L2 误差为 0.0002072。

同一 90-token 数学题在温度 0.6 和 1.0 下均得到 `a=ln2`。
两次分别生成 998 和 839 个 token，解码为 100.31 和 99.78 token/s。
温度 0.6 下 opt2 曾生成 838 个 token，两次输出长度不同。

正式原始记录与汇总位于 `/data/build/bench-sm60-context/20261203T075706Z-raw.jsonl` 和
`/data/build/bench-sm60-context/20261203T075706Z-summary.json`。
独立审计、profile 分类和仓库微基准记录分别位于
`/data/build/pascal-prefill-results/opt3-matrix-audit.json`、
`/data/build/pascal-prefill-results/opt3-prefill-profile-summary.json` 和
`/data/build/pascal-prefill-results/opt3-repository-benchmark.log`。

## opt4 多序列长 prefill 注意力

### opt3 并发请求的调度基线

客户端并发数与一次 attention 前向中的序列数分别计数。两个独立的 32K 冷请求同时发起时，
每个请求均有 32,768 个未缓存输入 token。opt3 的单序列调度步使用原生 FP32 attention；
两次将不同请求装入同一步的前向使用 split-D。以下为 TP rank 0 单次 profile 的结果。
trace 直接记录每步总 query 数、序列数、kernel 次数和耗时；每个请求的 query/KV 长度
按调度器的 800-token 页边界、31,200-token 缓存检查点和请求剩余长度还原。

| 两请求共用的调度步 | 第一个请求 Q / KV | 第二个请求 Q / KV | 本步 17 次 split-D 的 GPU 时间 |
| --- | ---: | ---: | ---: |
| 第 4 步，8,000 个 query | 7,200 / 31,200 | 800 / 800 | 14.190 s |
| 第 5 步，7,968 个 query | 1,568 / 32,768 | 6,400 / 7,200 | 5.357 s |

四个独立 32K 冷请求的 rank 0 trace 共 18 个调度步。其中 13 步各含一个请求，
221 次单序列原生调用。其余五步各含两个请求，85 次 split-D 累计 36.539 s。
前两个双序列步与上表形状相同，各耗时 14.215、5.372 s。另三步如下。
该客户端四并发样本中，单次 attention 前向最多装入两条序列。

| 四请求调度中的双序列步 | 第一个请求 Q / KV | 第二个请求 Q / KV | 本步 17 次 split-D 的 GPU 时间 |
| --- | ---: | ---: | ---: |
| 第 9 步 | 1,568 / 32,768 | 6,400 / 6,400 | 5.010 s |
| 第 13 步 | 800 / 31,200 | 7,200 / 7,200 | 3.614 s |
| 第 14 步 | 1,568 / 32,768 | 6,400 / 13,600 | 8.328 s |

### 多序列计算与分派

`pascal_prefill_attention_multi` 复用 opt3 的 FP32 QK、在线 softmax 与 FP32 PV。
每条序列在当前 CUDA stream 上依次提交，使用该序列自己的页表行、packed query 起止位置
和 KV 长度。短序列只按自身容量提交 GEMM。一个前向调用分配一块可由所有序列复用的
临时区，大小取各序列需求的最大值。注意力的因果边界从本序列的 `KV−Q` 开始计算。

多序列分派适用于 SM60、FP16、每 rank 六个 Q 头和一个 KV 头、头维 256、分页大小
800 的普通因果 attention。一次前向含 2–8 条序列，packed query 总数上限 8,192，
至少一条序列含 128 个 query，各序列的 KV 上限为 32,768。短 query 可以和长 prefill
同批。完整 CUDA Graph 捕获和纯 decode 使用既有分派；单序列继续使用 opt3 算子。
启用 adaptive verification 时也保留原分派，因为 GPU 的逐序列验证行数可能超过 CPU 计数，
不能安全地把该 CPU 计数用作 query 容量上界。

metadata builder 从 runner 已持有的 CPU 元数据得到各序列的 query 长度和 KV 容量上界，
据此选择 GEMM 形状并计算临时区大小。实际读写范围、因果掩码和物理页仍从 GPU 元数据
取得。直接调用原生算子的图重放测试固定容量与分配，可在该范围内替换 GPU 端的实际长度。

### 多序列微基准

仓库微基准用 `--batch-sizes` 指定一次前向包含几条序列。默认值 1 复跑 opt3 七个单序列
控制组。2 和 4 会使用不同长度、独立页表行和打乱的物理页，逐请求、逐 query 分块与 FP32
参考结果比较。输出同时列出每条序列的误差和其中最大值。名称以 `synthetic` 开头的形状是
补充覆盖，包括极短 query 与长 prefill 同批；`service` 开头的形状按服务调度还原。

```bash
uv run --no-project .venv/bin/python benchmarks/kernels/benchmark_pascal_prefill_attention.py \
    --contexts 4096 32768 --batch-sizes 1 2 4 --repeats 3 --reference-query-chunk 32
```

在单张 P100 上从已安装的 wheel 运行上述命令共 15 组，包括 7 组单序列、5 组按 32K
服务调度还原的双序列和 3 组合成形状。所有 query 都通过按序列独立计算的 FP32 参考。
两种实现各测 3 次，下表为单卡、单层 CUDA event 的 eager 中位数。

| 32K 双序列形状（各序列 Q / KV） | split-D（ms） | 多序列原生（ms） | 加速倍数 |
| --- | ---: | ---: | ---: |
| 7,200 / 31,200 与 800 / 800 | 835.72 | 189.16 | 4.42 |
| 1,568 / 32,768 与 6,400 / 7,200 | 316.67 | 75.38 | 4.20 |
| 1,568 / 32,768 与 6,400 / 6,400 | 295.50 | 70.22 | 4.21 |
| 800 / 31,200 与 7,200 / 7,200 | 212.63 | 54.13 | 3.93 |
| 1,568 / 32,768 与 6,400 / 13,600 | 491.02 | 113.85 | 4.31 |

32K 的四序列合成组同时包含 1、4、1,568、6,400 个 query，耗时从 318.37 降至
78.45 ms。15 组中，各序列原生输出相对 FP32 的最大相对 L2 误差为 0.0002111，
最大绝对误差为 0.000973（向上取整）。PyTorch 统计的原生新增分配峰值至多 68.071 MiB。
逐序列误差、eager 与 CUDA Graph 重放的原始结果保存在
`/data/build/pascal-prefill-results/opt4-repository-benchmark.log`。

### opt4 双请求服务分派

在最终安装包上同时发送两个独立的 32K 冷请求，每个请求的 32,768 个输入 token 均由服务
重新计算，各生成一个 token。与 opt3 相同，9 个调度步中有 7 个单序列步和 2 个双序列步。
逐个检查四个 TP rank，每卡单序列原生调用 119 次，多序列原生调用 34 次，split-D 调用 0 次。
两版双序列步的 packed query 数依次都为 8,000、7,968。

| 一个 32K 双请求 profile 内的 GPU 耗时，四 rank 中位数 | opt3（s） | opt4（s） | 加速倍数 |
| --- | ---: | ---: | ---: |
| 两个双序列步的 attention | 19.570 | 4.470 | 4.38 |
| 全部九步的 attention，含内部 SGEMM | 32.624 | 17.557 | 1.86 |
| 四卡分别计首尾 GPU kernel 的时间跨度 | 97.333 | 82.726 | 1.18 |

七个单序列步的 attention 合计由 13.060 变为 13.086 s。上述计时来自单独的仪器化请求。
逐卡分派次数、GPU 耗时和请求缓存核验保存在
`/data/build/pascal-prefill-results/opt4-multi-profile-summary.json`。

### opt4 正式服务矩阵

最终 wheel 在 4×P100 TP4、MTP3、FP16 KV 下使用与 opt3 相同的固定输入 token，
每档独立运行三轮，另有四次预热。表内为中位数（最小值–最大值），吞吐单位为 token/s。
PP 使用新缓存盐值，统计全部未缓存输入 token 除以首个请求发起至最后一个首 token 到达的时间。
TG 重放前缀、每请求生成 256 个 token，只统计所有请求同时解码的共同窗口。每序列 TG 为总
TG 除以并发数。相对 opt3 PP 按两版三轮中位数计算。

| 输入 | 并发 | PP 总吞吐 | 相对 opt3 PP | TG 总吞吐 | 每序列 TG | MTP 接受率（%） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 1 | 902.49（902.41–903.57） | +0.05% | 87.14（86.52–87.42） | 87.14（86.52–87.42） | 51.0（51.0–51.0） |
| 4K | 2 | 901.47（900.52–903.60） | −0.17% | 120.12（119.70–120.27） | 60.06（59.85–60.13） | 50.5（50.1–50.5） |
| 4K | 4 | 951.39（949.11–953.25） | +6.56% | 166.50（165.91–166.74） | 41.62（41.48–41.69） | 50.8（50.8–51.0） |
| 32K | 1 | 787.95（786.95–788.22） | −0.005% | 66.00（65.72–66.01） | 66.00（65.72–66.01） | 43.8（43.8–43.9） |
| 32K | 2 | 791.23（790.57–791.31） | +17.97% | 69.86（69.60–74.42） | 34.93（34.80–37.21） | 45.3（44.9–50.8） |
| 32K | 4 | 790.74（790.62–791.43） | +16.59% | 86.46（84.93–86.82） | 21.62（21.23–21.71） | 46.9（44.4–47.0） |

32K 的 C1→C2 prefill 在 opt3 从 787.99 降至 670.70（−14.88%），在 opt4 从
787.95 升至 791.23（+0.42%）；C4 达到 790.74。这套负载下，原来的双并发吞吐下降已经消失。
4K 的 C1、C2 都在约 902 token/s，C4 相比 opt3 提升 6.56%。

32K 共同窗口的解码总吞吐相对 opt3 在 C2 和 C4 分别下降 4.54% 和 7.50%，MTP 接受率
中位数分别由 49.60% 降至 45.26%、由 51.99% 降至 46.95%。两版按试验轮次及请求索引
配对后，C2 的 6 条生成文本均有差异，C4 的 12 条中有 3 条一致。解码吞吐同时反映生成内容、
MTP 草稿接受情况和调度窗口，这组测量无法单独归因于其中一项。

正式数据位于 `/data/build/bench-sm60-context/20261203T091649Z-raw.jsonl` 和
`/data/build/bench-sm60-context/20261203T091649Z-summary.json`。逐请求 SSE 计数、
缓存命中及 MTP 计数的独立复核位于 `/data/build/pascal-prefill-results/opt4-matrix-audit.json`。

正式对照启动前按 TP rank 保留原 GDN 调优选择。两棵 AOT 缓存目录共复制并核验 48 对文件，
其中运行时实际使用的 backbone 目录含 24 对调优文件，与 opt3 逐字节一致。
新增 recurrent kernel 的 IR、PTX 和 SASS 也与 opt3 一致；部分 cubin 的字节差异只在调试信息。
活动目录、文件写入位置及逐项指纹见
`/data/build/pascal-prefill-results/opt4-active-cache-audit.json`。
