# FastCsmIlu

面向天数智芯 CoreX 的独立推理算子库。使用 PyTorch Tensor 作为接口，提供 CUDA C++ 和 Triton 实现，以及用于数值对照的 PyTorch 参考实现。库本身不依赖 vLLM、vllm-iluvatar 或 ixformer。

**第一阶段只实现 RMSNorm 前向。** 原生扩展可选，Python 包名和 Torch 算子命名空间均为 `fastcsmilu`。标准 CUDA 路径也可用于开发和测试。已在天数 MR-V100（ivcore11，CoreX 5.0.1，PyTorch 2.13.0，Triton 3.6.0）上验证原生 wheel 构建、加载和两种 GPU 后端。ivcore30 尚未实机验证。

## 快速开始

使用 Python 3.10+，先在独立环境安装与设备匹配的 PyTorch（>=2.4）。Triton 使用当前硬件及 PyTorch 配套的版本。安装命令从仓库根目录执行，使用 `--no-deps` 避免替换环境里的厂商包。

### 1. 选择一种安装方式

**纯 Python / Triton**

```bash
python -m pip install --no-deps -e .
```

默认不编译原生扩展。CPU 可以使用参考实现。已有兼容 Triton 的 GPU 环境可直接调用 Triton。未安装 Triton 也可以使用参考实现或原生扩展。

**天数 GPU / CoreX 原生扩展**

在 Linux 目标机加载 CoreX SDK 环境，准备 CoreX PyTorch、配套 Triton、CMake 3.25+、C++20 编译器、Python 开发头文件、setuptools>=68 和 wheel。建议安装 Ninja。

```bash
# 根据本机 SDK 路径与芯片设置，不能用其他架构的 wheel 替代
export COREX_HOME=/usr/local/corex
export COREX_ARCH=ivcore11    # 或 ivcore30
bash scripts/build.sh corex
python -m pip install --no-deps --force-reinstall dist/corex/*.whl
```

如果容器用户与挂载仓库的属主不同，`scripts/build.sh` 仅在构建进程中设置 `SETUPTOOLS_SCM_IGNORE_DUBIOUS_OWNER=1`。当 Git 拒绝读取仓库时，容器中的 setuptools_scm 会跳过 Git 文件发现。项目版本由 `pyproject.toml` 指定，原生源码由 `MANIFEST.in` 收录。无需修改 Git 信任配置或宿主机目录属主。

`cmake/CoreX.cmake` 在启用 CUDA 语言前选择 CoreX clang++，以 ivcore 模式编译 .cu 文件。未指定 COREX_ARCH 时构建停止。若 PyTorch 提供 `torch.corex_arch`，加载时会检查架构。不同架构的 wheel 请分目录保存。

**标准 CUDA 原生扩展**

准备与 PyTorch 匹配的 CUDA Toolkit、CMake 3.25+、支持 C++20 的编译器、setuptools>=68、wheel。默认使用当前 GPU 的计算能力。无 GPU 的构建机应显式提供 `CMAKE_CUDA_ARCHITECTURES`。

```bash
bash scripts/build.sh cuda
python -m pip install --no-deps --force-reinstall dist/cuda/*.whl
```

Windows 可在配置好 MSVC 和 CUDA 的 PowerShell 中执行以下命令。

```powershell
$env:FASTCSMILU_BUILD = "cuda"
python -m pip wheel --no-build-isolation --no-deps . -w dist/cuda
python -m pip install --no-deps --force-reinstall (Get-ChildItem dist/cuda/*.whl).FullName
```

原生开发模式可设置 `FASTCSMILU_BUILD=corex` 或 `cuda` 后执行 `python -m pip install -e . --no-deps --no-build-isolation`。修改 C++ / CUDA 后需重新编译。更换编译目标或 PyTorch ABI 时，使用干净的源码目录及构建目录，避免导入残留的 `_C`。可用 `MAX_JOBS` 设置并行编译数，默认 2。

### 2. 在仓库外验证安装

安装 wheel 后先切换到源码目录之外，避免同名源码包遮蔽已安装的二进制扩展。

```bash
python -c "import fastcsmilu as f; print(f.__file__, f.compiled_arch, f.available_backends())"
```

`compiled_arch` 为 `ivcore11`、`ivcore30`、`cuda` 或 `None`。后者表示未加载原生扩展。`available_backends()` 只检查候选后端是否存在，不保证当前平台能执行 JIT 或支持所有数据类型。验证硬件时请指定后端并执行实际计算。

```python
import torch
import fastcsmilu as fc

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(32, 4096, device=device, dtype=torch.float16)
weight = torch.ones(4096, device=device, dtype=x.dtype)
y = fc.ops.rms_norm(x, weight, eps=1e-6)
for backend in fc.available_backends():
    out = fc.ops.rms_norm(x, weight, backend=backend)
    torch.testing.assert_close(out, y)
```

## RMSNorm 接口约定

```python
fastcsmilu.ops.rms_norm(x, weight, eps=1e-6, *, backend="auto")
```

对最后一维 H 归一化。FP32 计算平方和、倒平方根和权重乘法，最后转回输入类型。

```text
y = x * rsqrt(mean(x², dim=-1, keepdim=True) + eps) * weight
```

| 参数 | 约定 |
| --- | --- |
| x | 稠密 Tensor，形状 [..., H]，H > 0，可有零行 |
| weight | [H]，与 x 同设备、同类型，普通 RMSNorm 权重 |
| dtype | FP16、BF16 或 FP32。实际支持还取决于硬件 |
| eps | 可用 FP32 表示的正的正规数，默认 1e-6 |
| 返回值 | 新 Tensor，形状、类型和设备与 x 相同，不原地修改输入 |

| backend | 执行路径 |
| --- | --- |
| auto | CPU 或需要求导时走 reference。推理 GPU 优先原生扩展，然后是适用的 Triton，最后为 reference |
| cuda | 调用 `torch.ops.fastcsmilu.rms_norm`，包括 CoreX CUDA 兼容路径。每行一个 block，256 个线程共享内存归约 |
| triton | 每行一个 program，按 2 的幂次分块，mask 处理尾部。首版 H 上限 16384 |
| reference | PyTorch 参考实现，可用于 CPU、GPU、自动求导及精度对照 |

显式选择不可用后端会报错。实际编译或执行失败时不自动吞掉异常。GPU 内核仅用于前向推理，参数启用梯度时请使用 `torch.inference_mode()`。公共接口将非连续 GPU 输入转成连续布局，可能产生额外拷贝。原生 Torch 入口要求连续输入，只在安装原生扩展后注册。首版未做自动调优，auto 是确定性优先级，不代表每个 shape 的最优性能。

## 完整项目结构

### 已实现的第一阶段

```text
FastCsmIlu/
├── pyproject.toml                     包元数据、测试配置和依赖声明
├── setup.py                           选择 python / corex / cuda，驱动 CMake
├── CMakeLists.txt                     生成 fastcsmilu._C，链接当前环境的 Torch
├── MANIFEST.in                        源码发行包包含原生代码、示例和测试
├── cmake/
│   └── CoreX.cmake                    CoreX 编译器选择与架构校验
├── include/fastcsmilu/
│   └── rms_norm.h                     不依赖 Torch Tensor 的 launcher 接口
├── csrc/
│   ├── bindings/normalization.cpp      PyTorch schema、设备检查、当前 stream 和注册
│   └── normalization/rms_norm.cu       模板内核、数据类型分派和启动函数
├── fastcsmilu/
│   ├── __init__.py                    公开 ops、后端查询与构建信息
│   ├── _extension.py                  装载扩展、检查架构、注册 FakeTensor 实现
│   ├── ops/
│   │   ├── __init__.py                统一算子入口
│   │   └── normalization.py           输入校验、布局处理和后端调用
│   ├── dispatch/__init__.py           后端可用性与选择规则
│   └── backends/
│       ├── __init__.py
│       ├── reference.py               PyTorch FP32 参考实现
│       └── triton/
│           ├── __init__.py
│           └── normalization.py       Triton JIT 内核和调用封装
├── tests/
│   ├── test_rms_norm.py               精度、边界、梯度与错误行为
│   └── test_gpu_integration.py         opcheck、动态图捕获和 CUDA Graph 回放
├── examples/rms_norm.py               多后端调用示例
├── benchmarks/rms_norm.py             GPU 计时与有效带宽估算
├── scripts/build.sh                   Linux wheel 构建入口
└── README.md
```

### 项目目录规划

下图展示 FastCsmIlu 的目标目录结构，包含尚未实现的算子和模块。当前可用的文件及路径见上方的「已实现的第一阶段」。

<details>
<summary>展开完整目录树</summary>

```text
FastCsmIlu/
├── CMakeLists.txt
├── CMakePresets.json
├── pyproject.toml
├── setup.py
├── version.json
├── README.md
├── LICENSE
├── .gitignore
│
├── cmake/                              # CMake 构建配置
│   ├── FindCoreX.cmake
│   ├── Dependencies.cmake
│   ├── CompilerFlags.cmake
│   └── Architecture.cmake
│
├── include/                            # 公共 C++ / CUDA 头文件
│   └── fastcsmilu/
│       ├── core/
│       │   ├── types.h
│       │   ├── macros.h
│       │   ├── traits.h
│       │   └── status.h
│       ├── device/
│       │   ├── memory.cuh
│       │   ├── vectorize.cuh
│       │   ├── reduction.cuh
│       │   ├── warp.cuh
│       │   ├── block.cuh
│       │   └── math.cuh
│       ├── arch/
│       │   ├── common.cuh
│       │   ├── ivcore11.cuh
│       │   └── ivcore30.cuh
│       └── ops/
│           ├── normalization.h
│           ├── activation.h
│           ├── rope.h
│           ├── gemm.h
│           └── attention.h
│
├── csrc/                               # CUDA C++ 实现
│   ├── activation/
│   │   ├── silu.cu
│   │   ├── gelu.cu
│   │   └── silu_and_mul.cu
│   ├── normalization/
│   │   ├── rmsnorm.cu
│   │   ├── layernorm.cu
│   │   └── fused_add_rmsnorm.cu
│   ├── rope/
│   │   ├── rotary_embedding.cu
│   │   └── mrope.cu
│   ├── fusion/
│   │   ├── fused_qk_rmsnorm.cu
│   │   ├── fused_qk_rmsnorm_gate.cu
│   │   └── fused_qk_rmsnorm_rope_gate.cu
│   ├── gemm/
│   │   ├── common/
│   │   ├── gemm/
│   │   ├── gemv/
│   │   ├── grouped_gemm/
│   │   ├── quant_gemm/
│   │   └── fused_gemm/
│   ├── attention/
│   │   ├── common/
│   │   ├── flash/
│   │   ├── paged/
│   │   ├── mla/
│   │   ├── sparse/
│   │   └── linear/
│   ├── kv_cache/
│   ├── quantization/
│   ├── moe/
│   ├── reduction/
│   ├── layout/
│   └── bindings/                       # PyTorch C++ 注册层
│       ├── module.cpp
│       ├── activation.cpp
│       ├── normalization.cpp
│       ├── rope.cpp
│       ├── fusion.cpp
│       ├── gemm.cpp
│       ├── attention.cpp
│       └── moe.cpp
│
├── fastcsmilu/                         # Python 算子库
│   ├── __init__.py
│   ├── version.py
│   ├── _extension.py
│   ├── _meta.py
│   ├── ops/                            # 对外统一算子 API
│   │   ├── __init__.py
│   │   ├── activation.py
│   │   ├── normalization.py
│   │   ├── rope.py
│   │   ├── fusion.py
│   │   ├── gemm.py
│   │   ├── linear.py
│   │   ├── moe.py
│   │   ├── kv_cache.py
│   │   ├── quantization.py
│   │   └── attention/
│   │       ├── __init__.py
│   │       ├── flash.py
│   │       ├── paged.py
│   │       ├── mla.py
│   │       ├── sparse.py
│   │       └── linear.py
│   ├── backends/                       # 不同实现后端
│   │   ├── __init__.py
│   │   ├── cuda/
│   │   │   ├── normalization.py
│   │   │   ├── activation.py
│   │   │   ├── gemm.py
│   │   │   └── attention/
│   │   ├── triton/
│   │   │   ├── common/
│   │   │   ├── activation/
│   │   │   ├── normalization/
│   │   │   ├── rope/
│   │   │   ├── fusion/
│   │   │   ├── gemm/
│   │   │   ├── attention/
│   │   │   ├── moe/
│   │   │   └── quantization/
│   │   └── reference/                  # PyTorch 参考实现
│   │       ├── normalization.py
│   │       ├── activation.py
│   │       ├── rope.py
│   │       ├── gemm.py
│   │       └── attention.py
│   ├── dispatch/                       # 算子调度
│   │   ├── __init__.py
│   │   ├── registry.py
│   │   ├── selector.py
│   │   ├── capability.py
│   │   └── config.py
│   ├── tuning/                         # 性能调优
│   │   ├── autotune.py
│   │   ├── cache.py
│   │   └── configs/
│   │       ├── ivcore11/
│   │       └── ivcore30/
│   ├── nn/                             # 可选的 PyTorch Module
│   │   ├── normalization.py
│   │   ├── linear.py
│   │   └── attention.py
│   └── utils/
│       ├── device.py
│       ├── dtype.py
│       ├── logger.py
│       └── validation.py
│
├── tests/                              # 正确性测试
│   ├── conftest.py
│   ├── activation/
│   ├── normalization/
│   ├── rope/
│   ├── fusion/
│   ├── gemm/
│   ├── attention/
│   ├── moe/
│   ├── quantization/
│   └── integration/
│
├── benchmarks/                         # 性能测试
│   ├── common/
│   ├── activation/
│   ├── normalization/
│   ├── fusion/
│   ├── gemm/
│   ├── attention/
│   └── moe/
│
├── examples/                           # 使用示例
│   ├── rmsnorm.py
│   ├── fused_qk_norm.py
│   ├── gemm.py
│   └── paged_attention.py
│
├── scripts/                            # 构建与测试脚本
│   ├── build.sh
│   ├── install.sh
│   ├── test.sh
│   └── benchmark.sh
│
├── third_party/                        # 第三方依赖（按需）
│
└── docs/
    ├── architecture/
    ├── operators/
    ├── development/
    ├── benchmark/
    └── api/
```

</details>

### 后续扩展约定（规划，尚未实现）

| 路径 | 范围 |
| --- | --- |
| `include/fastcsmilu/{core,device,arch,ops}/` | 通用类型、向量化访存、归约、芯片专用原语和 launcher 声明 |
| `csrc/{activation,normalization,rope,fusion}/` | SiLU、LayerNorm、RoPE、残差及 QK Norm 融合 |
| `csrc/gemm/{common,gemm,gemv,grouped_gemm,quant_gemm,fused_gemm}/` | 分块、流水线、不同 M/N/K 与量化布局 |
| `csrc/attention/{common,flash,paged,mla,sparse,linear}/` | 在线 Softmax、变长序列、Paged Prefill/Decode、MLA、稀疏和线性注意力 |
| `csrc/{kv_cache,quantization,moe,reduction,layout}/` | KV 写入和布局转换、量化、专家路由与聚合 |
| `csrc/bindings/<family>.cpp` | 按算子族注册原生 Torch 接口 |
| `fastcsmilu/ops/` | Linear、GEMM、RoPE、Fusion、MoE、Attention 等公开接口 |
| `fastcsmilu/backends/{cuda,triton,reference}/` | 实现增多后按算子族拆分，CUDA 薄封装按需添加 |
| `fastcsmilu/{dispatch,tuning}/` | 设备能力、形状约束、离线调优配置和结果缓存 |
| `fastcsmilu/{nn,utils}/` | 可选的 torch.nn 模块及公共工具 |
| `tests/ benchmarks/ examples/ docs/` | 按算子族维护精度、性能、使用方式和接口契约 |

新增算子先确定形状、stride、精度和是否原地修改，再编写参考实现与测试。CUDA 实现需加入 CMake 源文件列表、注册 schema 和 FakeTensor 行为。Triton 在选中时才导入。最后从 ops 导出并补齐 benchmark。模型注册、框架元数据转换、KV 分配和厂商算子回退由上层适配项目管理。

## 测试与性能测量

需要按平台批量测试 RMSNorm 并保存报告时，参见 [CUDA 与 CoreX 性能测试命令](performance/README.md)。可先用 `--dry-run` 检查参数和报告路径。

以下三条命令依次运行完整测试、RMSNorm 多后端示例和 GPU 性能基准。先安装 pytest 和对应平台的 FastCsmIlu。

### 本地 Windows（PowerShell，Conda）

在已可编辑安装 FastCsmIlu 的 `pytorch_cv` 环境中执行。

```powershell
conda activate pytorch_cv
cd D:\workspace\learing\FastCsmIlu

python -m pytest -q
python examples/rms_norm.py
python benchmarks/rms_norm.py
```

### 天数服务器（CoreX 容器）

在 169 宿主机上进入容器。已在容器内时跳过这一步。

```bash
docker exec -it corex501_qwen bash
```

在容器内按上文安装 CoreX wheel 后执行。Python 3.12 下设置 `PYTHONSAFEPATH=1`，避免 `python -m pytest` 优先导入仓库中未编译的同名源码包。

```bash
cd /workspace/FastCsmIlu
export PYTHONSAFEPATH=1

python -m pytest -q
python examples/rms_norm.py
python benchmarks/rms_norm.py
```

### 自定义性能测试参数

```bash
python benchmarks/rms_norm.py --rows 256 --hidden 4096 --dtype float16 --iters 100
python benchmarks/rms_norm.py --rows 1 --hidden 4096 --backend triton
```

GPU 测试按可用后端收集。缺少原生扩展时，原生注册检查会跳过。验收 CoreX 原生 wheel 时，应先确认 `compiled_arch` 与设备匹配，后端列表同时包含 cuda 和 triton，并检查跳过项。动态行数测试使用 `torch.compile(..., backend="eager", fullgraph=True)`，只验证图捕获，不覆盖所有编译器优化。

Benchmark 先对照参考结果，再预热 10 次，用 GPU Event 测量 7 组循环的单次平均耗时并报告中位数。有效带宽按输入、权重各读一次和输出写一次估算，不等于硬件计数器测得的实际显存带宽。首次 JIT 编译不计入稳态结果。
