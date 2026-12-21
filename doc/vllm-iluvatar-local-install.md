# vllm-iluvatar 本地源码安装与更新

[返回 FastCsmIlu](../README.md) · [CoreX 5.0.1 容器启动与验证](corex-5.0.1.md) · [插件架构](plugin-architecture.md)

本文以 169 服务器的 `corex501_qwen` 容器为例，将镜像预装的插件切换到 `/workspace/vllm-iluvatar` 的源码。保留容器中的 vLLM、CoreX PyTorch、Triton 和 ixformer。本文只涉及插件，安装 FastCsmIlu 请看 [README](../README.md)。

**已经安装过的环境**可以先在容器里运行 `python3 -m pip list --editable`。如果结果包含下面这一行，直接看[日常更新](#日常更新)。

```text
vllm_iluvatar    0.31.0    /workspace/vllm-iluvatar
```

这里的 Develop 指 pip 的可编辑安装（`-e`），无需切换 Git 分支。版本号相同的两次安装也可能对应不同的源码提交。

## 进入容器

仅以下命令在 **169 宿主机**执行。确认源码所在目录已挂载到容器中，且输出显示 `rw=true`。

```bash
sudo docker inspect corex501_qwen \
  --format '{{range .Mounts}}{{println .Source "->" .Destination "rw=" .RW}}{{end}}'
sudo docker exec -it corex501_qwen bash
```

下文命令均在**容器内的 Bash** 执行。源码目录应能长期保留，构建生成的文件也会写回挂载目录。不要在多个架构或 Python 版本不同的容器间共用同一份编译产物。

## 首次安装前检查

### 1. 确认解释器、插件来源和构建环境

在源码目录外检查，避免当前目录中的同名包掩盖实际安装位置。

```bash
cd /tmp
command -v python3
python3 -m pip --version
python3 -m pip show vllm-iluvatar
python3 -m pip list | grep -Ei '^(vllm|torch|triton|ixformer|setuptools|wheel|packaging|ninja) '
python3 -m pip freeze > /tmp/vllm-before-editable.txt
cat /workspace/vllm-iluvatar/version.json
ixsmi
cmake --version
"${COREX_HOME:-${COREX_SDK_DIR:-/usr/local/corex}}/bin/clang++" --version
python3 - <<'PY'
import os
import sys
import torch
import ixformer

print("Python", sys.version)
print("Torch", torch.__version__, "ixformer", ixformer.__file__)
print("GPU visible", torch.cuda.is_available())
print("COREX_ARCH", os.getenv("COREX_ARCH"), "CUDA_ARCH", os.getenv("CUDA_ARCH"))
print("torch.corex_arch", getattr(torch, "corex_arch", None))
PY
```

本文核对的源码为 `main@e3b2c659`。更新源码后，以该版本的 `version.json`、`pyproject.toml`、`setup.py` 和 `CMakeLists.txt` 为准。

| 检查项 | 0.31.0 源码要求或示例环境 |
| --- | --- |
| Python 与 vLLM | Python ≥ 3.10，示例使用 3.12。vLLM ≥ 0.31.0 且 < 0.32.0 |
| GPU 依赖 | CoreX PyTorch ≥ 2.10.0、Triton ≥ 3.6.0、ixformer ≥ 0.7.0 |
| CoreX | ixruntime、ixdriver ≥ 5.0.0，ixcc、ixsdk ≥ 22.1.0。示例镜像为 CoreX 5.0.1 |
| 构建工具 | CMake ≥ 3.25、CoreX clang++、Python 开发头文件、setuptools 和 wheel。推荐 Ninja |

如果 vLLM 版本不匹配或无法导入 torch、ixformer，先核对容器镜像和 SDK。保留原始镜像或匹配的插件 wheel 以便回退。`pip freeze` 仅记录版本，无法恢复镜像中的二进制文件。

### 2. 检查 Git 仓库所有权

```bash
cd /workspace/vllm-iluvatar
id
ls -ldn . .git
git status --short
git log -1 --oneline
```

如果源码同步时没有带上 `.git`，可跳过 Git 检查，构建记录中的提交号可能为 `unknown`。如果报 `fatal: detected dubious ownership`，通常是挂载目录的属主 UID 与容器内用户不同。确认该仓库可信后，使用执行 pip 的同一用户添加单目录例外。

```bash
git config --global --add safe.directory /workspace/vllm-iluvatar
git -C /workspace/vllm-iluvatar status --short
```

即使日志已打印 `Wrote vllm_iluvatar/_git_id.py`，生成 Editable 元数据时仍可能失败。`setup.py` 读取提交号时使用的临时 Git 配置不会传给后续打包工具。修复后直接重试安装，无需清理编译缓存或修改宿主机目录属主。

### 3. 设置编译架构

对照 `ixsmi`、镜像的 `COREX_ARCH` 和 `torch.corex_arch` 确认目标。若结果不一致，先核对镜像和实际设备。当前源码支持 `ivcore11` 和 `ivcore30`。以下示例适用于已确认的 MR-V100（`ivcore11`），使用 `ivcore30` 时相应修改第一行。

```bash
export CUDA_ARCH=ivcore11
export TORCH_CUDA_ARCH_LIST="$CUDA_ARCH"
export VLLM_ILUVATAR_MAX_JOBS=8
export CMAKE_BUILD_TYPE=RelWithDebInfo
```

`setup.py` 优先读取 `CUDA_ARCH`，其次读取 `COREX_ARCH`。新开 Bash 后重新设置这些变量。内存紧张时可将并行任务数降至 2 或 4。

## 首次切换到 Editable 安装

先正常停止使用该插件的推理服务及 Worker。如果已经卸载过预装插件，跳过第一段。只卸载 `vllm-iluvatar`，保留 `vllm` 本体。

```bash
cd /tmp
python3 -m pip uninstall -y vllm-iluvatar
```

在插件源码根目录安装。当前版本会编译 `vllm_iluvatar._C` 和预加载库，首次构建需要时间。

```bash
set -o pipefail
cd /workspace/vllm-iluvatar && \
  python3 -m pip install -e . --no-build-isolation --no-deps -v \
  2>&1 | tee /tmp/vllm-iluvatar-install.log
```

- `-e .` 将当前源码目录注册为可编辑项目。安装后保持挂载路径不变。
- `--no-build-isolation` 让构建过程使用容器现有的 PyTorch、ixformer 和构建工具。
- `--no-deps` 保留镜像配套依赖。若源码更新了依赖要求，需要另行核对。
- `pipefail` 让 pip 失败时整条管道返回失败状态，完整输出保存在容器的 `/tmp` 中。

## 验证安装

在源码目录外启动新的 Python 进程。先确认 `Editable project location`，再核对 Python 文件、原生扩展、编译架构和 vLLM 实际选中的平台。

```bash
cd /tmp
python3 -m pip show vllm-iluvatar
python3 -m pip list --editable
python3 - <<'PY'
from importlib.metadata import entry_points
from pathlib import Path
import os
import torch
import ixformer
import vllm_iluvatar
import vllm_iluvatar._C
from vllm.platforms import current_platform

src = Path("/workspace/vllm-iluvatar").resolve()
for mod in (vllm_iluvatar, vllm_iluvatar._C):
    path = Path(mod.__file__).resolve()
    print(mod.__name__, path)
    assert path.is_relative_to(src), f"加载路径不在源码目录内: {path}"

arch = str(torch.ops._C.compiled_cuda_arch())
print("Compiled arch", arch)
expected = os.getenv("CUDA_ARCH") or os.getenv("COREX_ARCH") or getattr(torch, "corex_arch", None)
if expected:
    assert arch == expected, (arch, expected)

for group in ("vllm.platform_plugins", "vllm.general_plugins"):
    plugins = [ep.value for ep in entry_points(group=group) if ep.name == "iluvatar"]
    print(group, plugins)
    assert len(plugins) == 1, (group, plugins)

print("Platform", type(current_platform))
assert type(current_platform).__name__ == "IluPlatform"
PY
python3 -m pip check
```

预期两个文件都来自 `/workspace/vllm-iluvatar/vllm_iluvatar/`，编译架构与目标设备一致，两个入口分别指向 `register_platform` 和 `register_general`，平台为 `IluPlatform`。通过后按[容器启动与验证](corex-5.0.1.md)中的模型示例重新启动服务并发送测试请求。

## 日常更新

同步前先停止使用这份源码的服务，避免 Worker 在运行中加载不同版本。新终端需要先恢复[编译参数](#3-设置编译架构)。只改 Python 时可跳过编译参数。

| 同步的内容 | 处理方式 |
| --- | --- |
| 已有 `.py` 文件、Python 编写的 Triton 内核 | 重新启动服务及全部 Worker。Triton 按需重新编译 |
| `csrc/` 下的 C++、CUDA 或头文件 | 增量编译后重启服务 |
| 新增 Python 包、插件入口、`setup.py`、`pyproject.toml` 或整仓更新 | 重新执行 Editable 安装，再验证并重启。无需先卸载 |
| 更换 GPU 架构、CoreX SDK、PyTorch ABI，或构建缓存指向旧路径 | 检查依赖和编译架构，清理旧产物后重装 |

**仅增量编译原生扩展**

```bash
cd /workspace/vllm-iluvatar && python3 setup.py build_ext --inplace
```

**整仓更新或需要刷新安装元数据**

```bash
cd /workspace/vllm-iluvatar && \
  python3 -m pip install -e . --no-build-isolation --no-deps -v
```

可用 `git log -1 --oneline` 和 `cat vllm_iluvatar/_git_id.py` 对比源码提交与构建记录。只改 Python 时，构建记录可能保持上次的值。

**按需清理后重装**

仓库的清理脚本会删除 `build/`、`build_pip/`、`dist/`、包元数据和源码内的 `_C*.so` 等文件。先把需要保留的 wheel 移到这些目录之外。注意挂载目录中的删除操作也会影响宿主机。

```bash
cd /workspace/vllm-iluvatar && \
  bash clean_vllm_iluvatar.sh && \
  python3 -m pip install -e . --no-build-isolation --no-deps -v
```

## 常见问题与回退

| 现象 | 排查方法 |
| --- | --- |
| `metadata-generation-failed` | 从安装日志往前找第一条错误。如果含 `dubious ownership`，按上文处理 Git 信任配置 |
| 找不到 CoreX clang++ 或 ixformer | 检查 SDK 根目录和当前 Python 环境。确认 ixformer 包含 `csrc/include/` 和 `libixformer*.so` |
| 加载了旧版本或出现重复插件入口 | 在 `/tmp` 检查 `python3 -m pip show vllm-iluvatar`、`python3 -m site` 和 `echo "$PYTHONPATH"`，确认服务与安装使用同一个解释器 |
| `_C` 导入失败或 `undefined symbol` | 检查 Torch、ixformer、CoreX 版本是否配套。可用 `ldd /workspace/vllm-iluvatar/vllm_iluvatar/_C*.so` 排查动态库，再按需干净重建 |

需要恢复预装版本时，先停服务。在源码目录外安装事先保留、与原镜像匹配的 wheel，替换下面的示例路径。

```bash
cd /tmp
python3 -m pip install --no-deps --force-reinstall /path/to/original/vllm_iluvatar-0.31.0-*.whl
python3 -m pip show vllm-iluvatar
python3 -c 'import vllm_iluvatar; print(vllm_iluvatar.__file__)'
```

恢复后确认不再显示 `Editable project location`，导入路径指向预装环境。没有原始 wheel 时，可用原镜像另建容器并验证，再切换服务。只重启原容器不会撤销 pip 安装。
