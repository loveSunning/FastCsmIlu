# RMSNorm 性能诊断

[返回基准测试](README.md) · [CUDA 入口](cuda/diagnose.py) · [CoreX 入口](corex/diagnose.py) · [命令生成与归档](_diagnose.py)

先用基准测试找到慢的形状，再用相同的 rows、hidden 和 dtype 做诊断。分析器可能插入同步或重放内核，比较优化前后的延迟请用未挂载分析器的 GPU Event 基准。

| 想回答的问题 | NVIDIA CUDA | 天数 CoreX | 先看什么 |
| --- | --- | --- | --- |
| GPU 在等 CPU 吗？ | [nsys](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) | [ixsys](https://github.com/Deep-Spark/iluvatar-agent-skills/blob/main/skills/iluvatar-ixsys-guide/SKILL.md) | 主机 API 调用、GPU 时间线、相邻内核间隙 |
| 单次内核受什么限制？ | [ncu](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) | [ixkn-cli](https://github.com/Deep-Spark/iluvatar-agent-skills/blob/main/skills/iluvatar-ixkncli-guide/SKILL.md) | 启动规模、计算与访存吞吐、占用率和等待原因，按设备实际提供的指标分析 |
| 扩展里有哪些设备镜像？ | [cuobjdump](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#cuobjdump) | [ixobjdump](https://github.com/Deep-Spark/iluvatar-agent-skills/blob/main/skills/iluvatar-ixobjdump-guide/SKILL.md) | 目标架构、函数名、数据类型特化 |
| 编译后生成了什么指令？ | [nvdisasm](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#nvdisasm) | `ixobjdump --sass` | 加载、转换、归约、同步和写回指令 |

CoreX 部分按 Deep-Spark 的 ixToolkit 5.0.0 命令资料编写。仓库记录的目标环境是 [CoreX 5.0.1](../doc/corex-5.0.1.md)，具体选项和指标以目标机所装工具为准。[天数文档中心](https://developer.iluvatar.com/docs) 提供 ixSYS 和 ixKN 使用指南。这里用 `ixobjdump` 输出设备伪汇编，未假定另有独立的天数版 `nvdisasm`。两种平台的指令、计数器名称和百分比不能直接一一换算。

## 1. 预览命令

从仓库根目录运行。每次指定一个工具。加上 `--dry-run` 只显示命令计划，不查找分析器、导入 PyTorch、访问 GPU、复制二进制或写报告。预览中 `<extension>` 代表正式运行时定位的原生模块。

```text
python performance/cuda/diagnose.py ncu --rows 256 --hidden 4096 --dtype float16 --dry-run
python performance/corex/diagnose.py ixkn-cli --rows 256 --hidden 4096 --dtype float16 --dry-run
python performance/cuda/diagnose.py nvdisasm --dry-run
python performance/corex/diagnose.py ixobjdump --dry-run
```

## 2. NVIDIA CUDA

在装好 CUDA 版 FastCsmIlu 的环境中使用。动态分析需能访问 GPU，Nsight Systems、Nsight Compute 和 CUDA Toolkit 的相应命令需在 PATH 上。每行单独执行。

```powershell
python performance/cuda/diagnose.py nsys --rows 256 --hidden 4096 --dtype float16
python performance/cuda/diagnose.py ncu --rows 256 --hidden 4096 --dtype float16
python performance/cuda/diagnose.py cuobjdump
python performance/cuda/diagnose.py nvdisasm
```

| 工具 | 脚本执行的操作 | 主要文件 |
| --- | --- | --- |
| `nsys` | `profile --trace=cuda --sample=none` 跟踪 CUDA API 和设备活动 | 用 Nsight Systems 打开 `timeline.nsys-rep` |
| `ncu` | `--set full --kernel-name regex:rms_norm` 选中一次目标内核，可能需要多轮重放 | 用 Nsight Compute 打开 `kernel.ncu-rep` |
| `cuobjdump` | 分别调用 `--list-elf`、`--dump-resource-usage` 和 `--dump-sass` | `images.txt`、`resources.txt`、`sass.txt` |
| `nvdisasm` | 先用 `cuobjdump --extract-elf all` 提取所有 cubin，再逐个调用 `nvdisasm` | `extract.txt`、各架构的 `*.cubin` 和 `*.cubin.sass.txt` |

`nvdisasm` 需要 cubin 输入，不能直接将 Python 的 `.pyd` 或 `.so` 交给它。多架构扩展要选与运行设备相符的镜像。若扩展只有 PTX，没有可提取的 cubin，这一步会报错。若 `ncu` 提示计数器权限不足，请查阅目标环境的 GPU 性能计数器访问策略。

## 3. 天数 CoreX

在已加载 CoreX SDK 且装有对应架构原生扩展的 Linux 环境中执行。两个动态工具都通过 PyTorch 的 CUDA 兼容接口运行本项目原生算子。

```bash
python performance/corex/diagnose.py ixsys --rows 256 --hidden 4096 --dtype float16
python performance/corex/diagnose.py ixkn-cli --rows 256 --hidden 4096 --dtype float16
python performance/corex/diagnose.py ixobjdump
```

| 工具 | 脚本执行的操作 | 主要文件 |
| --- | --- | --- |
| `ixsys` | `-o timeline --trace cuda --print-gpu-summary` 采集时间线，另存终端摘要 | `timeline*` 数据文件和 `profile.log` |
| `ixkn-cli` | `--set default -k '.*rms_norm.*'` 过滤内核并导出单次采样 | `kernel.ixkn-rep` |
| `ixobjdump` | 依次使用 `--lelf`、`--ltext`、`--sass`、`--xelf all`，分别列镜像、列函数、输出设备伪汇编和提取镜像 | `images.txt`、`functions.txt`、`sass.txt`、`extract.txt` 和提取的设备文件 |

在 ixKN 报告目录中可用 `ixkn-cli -i kernel.ixkn-rep --page details` 回看指标。若环境不同，可分别用 `ixsys -h`、`ixkn-cli -h`、`ixobjdump -h` 核对选项，用 `ixkn-cli --list-sets` 查看目标机提供的指标集。

## 4. 采集范围与报告位置

动态分析每次只接受一个形状和一个数据类型，默认 `256 × 4096`、`float16`，可改为 `bfloat16` 或 `float32`。脚本调用同平台的 `rms_norm.py --profile-only`，固定使用原生后端，校验扩展架构及计算结果，不生成基准 Markdown。

- **内核采样**。当前 [RMSNorm 启动函数](../csrc/normalization/rms_norm.cu#L37) 每次原生调用启动一个匹配内核。精度检查调用一次，预热调用十次。因此两端均使用 `--launch-skip 11 --launch-count 1`，采集第 12 次匹配。若未来改为多内核实现，需要重核过滤条件和跳过次数。
- **时间线**。采集整个进程，包括初始化、参考计算、精度检查和预热。看末尾连续 20 次 `rms_norm`，将主机发射间隙与设备实际执行时间分开。最后的同步用于等待完成。
- **静态分析**。默认定位已安装的 `fastcsmilu._C`。也可在工具名后加 `--binary` 指定本地 `.pyd` 或 `.so` 路径，绕过 Python 扩展导入和架构检查，适合离线分析。务必确认文件来自目标构建。工具在报告目录中分析临时副本，提取物保留在该目录中。静态结果覆盖二进制内的各个特化，与测试形状无关。

每次正式运行新建 `performance/reports/<平台>/<工具>/<UTC时间戳>/`。其中 `commands.txt` 记录实际工具命令，动态分析的 `profile.log` 合并标准输出和错误信息。若报告为空或未命中内核，先看日志和时间线中的真实函数名，再检查扩展来源及采样条件。

## 5. 针对当前 RMSNorm 的排查顺序

1. 固定 H 为 4096，对比 rows 为 1 和 256 的时间线。[内核](../csrc/normalization/rms_norm.cu#L12) 每行一个 block，每个 block 256 个线程。单行时只启动一个 block，低设备利用率可能源于并行度有限。
2. 在较大 rows 下比较访存吞吐、计算吞吐、可用的等待与占用指标。结合寄存器数量、共享内存使用和启动规模定位限制，避免只看单个百分比。
3. 在对应架构和数据类型的汇编中核对两次遍历输入、FP32 转换、共享内存归约和同步。源码中读取两遍输入，实际 DRAM 流量受缓存影响。基准报告的有效带宽只按读输入一次、读权重一次和写输出一次估算。
4. 修改内核后重新构建扩展，用同一形状重新测量未挂分析器的基准。确认数值检查通过，再比较延迟和诊断结果。
