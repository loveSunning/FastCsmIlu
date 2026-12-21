# RMSNorm 性能测试

在 **FastCsmIlu 仓库根目录**执行下列命令。CUDA 和 CoreX 使用相同的输入、精度检查与计时方法，各自生成独立的 Markdown 报告。

| 平台 | 测试脚本 | 要求的 `compiled_arch` | 报告目录 |
| --- | --- | --- | --- |
| NVIDIA CUDA | [cuda/rms_norm.py](cuda/rms_norm.py) | `cuda` | [reports/cuda/](reports/cuda/) |
| 天数 CoreX | [corex/rms_norm.py](corex/rms_norm.py) | `ivcore11` 或 `ivcore30` | [reports/corex/](reports/corex/) |

需要分析时间线、内核指标或反汇编时，请看 [RMSNorm 性能诊断命令与报告解读](diagnostics.md)。CUDA 支持 `nsys`、`ncu`、`cuobjdump` 和 `nvdisasm`，CoreX 支持 `ixsys`、`ixkn-cli` 和 `ixobjdump`。

## 1. 只检查命令

以下两条命令都可以在 PowerShell 和 Bash 中使用。加上 `--dry-run` 后只解析参数、显示测试计划和报告目录，不导入 torch 或 fastcsmilu，不访问 GPU，也不写入报告。此步骤需要 Python 3.10+，无法验证驱动、扩展或设备是否可用。

```text
python performance/cuda/rms_norm.py --rows 1 16 256 1024 --hidden 4096 --dtype float16 --backend cuda --dry-run
python performance/corex/rms_norm.py --rows 1 16 256 1024 --hidden 4096 --dtype float16 --backend cuda --dry-run
```

## 2. 正式测试

先按[项目安装说明](../README.md#快速开始)安装对应平台的原生扩展。Windows 使用配置好 CUDA 和 PyTorch 的 Python 环境，CoreX 使用已加载 SDK 和厂商 PyTorch 的 Linux 环境。脚本会检查扩展架构，即使只测对照后端也要求装好对应的原生包。

**两个平台的原生实现都使用 `--backend cuda`。** CoreX 通过 PyTorch 的 CUDA 兼容接口分派。脚本路径决定平台和报告位置，`--backend` 决定计时的实现。下面每一行都是独立命令，按需要选择一条。

### NVIDIA CUDA（PowerShell）

依次为默认测试、单个形状测试、原生实现与 PyTorch 参考实现对比。

```powershell
python performance/cuda/rms_norm.py
python performance/cuda/rms_norm.py --rows 256 --hidden 4096 --dtype float16 --backend cuda --warmup 10 --iters 100 --repeats 7
python performance/cuda/rms_norm.py --rows 1 16 256 1024 --hidden 4096 5120 --dtype float16 --backend cuda reference
```

### 天数 CoreX（Bash）

在容器内切换到挂载的仓库根目录，选择与 CUDA 相同的一组参数，便于对照。

```bash
python performance/corex/rms_norm.py
python performance/corex/rms_norm.py --rows 256 --hidden 4096 --dtype float16 --backend cuda --warmup 10 --iters 100 --repeats 7
python performance/corex/rms_norm.py --rows 1 16 256 1024 --hidden 4096 5120 --dtype float16 --backend cuda reference
```

### 参数

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--rows` | `1 16 256 1024` | 二维输入的行数，可给多个正整数 |
| `--hidden` | `4096` | 最后一维宽度 H，可给多个正整数。每种宽度与每种行数组合 |
| `--dtype` | `float16` | 每次选择 `float16`、`bfloat16` 或 `float32`，设备需支持该类型 |
| `--backend` | `cuda` | 可选择多个实现，如 `cuda reference triton`。Triton 需要兼容安装且 H ≤ 16384 |
| `--warmup` | `10` | 每个形状、每个后端的预热次数 |
| `--iters` | `100` | 每组连续调用次数 |
| `--repeats` | `7` | 计时组数，建议使用奇数 |
| `--dry-run` | 关闭 | 只校验命令参数并打印计划 |

## 3. 读取报告

每条正式命令成功后输出一个文件，按平台保存到上表中的目录。文件名采用 `rms_norm_<dtype>_<UTC时间戳>.md`，终端最后一行给出完整路径。报告包含设备、Python 和 PyTorch 版本、扩展架构、运行参数、复现命令与各组结果。对比不同机器时请保持形状、精度、后端和计时参数一致。

- **正确性**。固定随机种子 42，输入为 `[rows, hidden]`，权重为 `[hidden]`，使用默认 `eps=1e-6`。每个后端先用 `torch.testing.assert_close` 与同一输入的 `reference` 结果对照，再进入预热和计时。后端缺失、精度检查或执行失败时终止，本次不生成成功报告。
- **Median (µs)**。在推理模式下用 GPU Event 测量每组耗时，换算为单次平均微秒数，再对各组取中位数。输入生成、正确性检查、首次编译和预热都在计时范围外。
- **Effective GB/s**。按读输入一次、读权重一次、写输出一次估算。计算式为 `(2 × rows × hidden + hidden) × 元素字节数 / Median(µs) / 1000`。此指标用于比较相同工作量下的吞吐，实际显存流量需要硬件计数器测量。

两个入口共用 [计时与报告代码](_rms_norm.py)。如需原有的单形状终端基准，可继续使用 [benchmarks/rms_norm.py](../benchmarks/rms_norm.py)。
