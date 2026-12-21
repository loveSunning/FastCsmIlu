# FastCsmIlu 构建详解：从 setup.py 到 CMakeLists.txt

[项目首页](../README.md) · [setup.py](../setup.py) · [CMakeLists.txt](../CMakeLists.txt) · [CoreX.cmake](../cmake/CoreX.cmake)

**读这两个文件时，先追踪一个产物 `fastcsmilu._C`。** 它是 Python 能导入的二进制扩展。[setup.py](../setup.py) 决定要不要构建它，告诉 CMake 使用哪个 Python、哪套 PyTorch、哪种 GPU 架构，以及把成品放在哪里。[CMakeLists.txt](../CMakeLists.txt) 负责把 C++ 绑定与 GPU 内核编译、链接成这个文件。最后由 setuptools 把它和 Python 代码一起装进 wheel。

下文行号对应仓库提交 `83e2241`。示例中的 Python 版本、平台标签和 GPU 架构取自一次已有的 Windows 构建，换环境时会变化。

## 1. 从安装命令看执行顺序

```text
python -m pip wheel --no-build-isolation --no-deps . -w dist/cuda
  └─ pyproject.toml 选择 setuptools.build_meta
      └─ setup.py 读取环境变量 FASTCSMILU_BUILD
          ├─ python（默认）→ 打包 Python 文件，跳过 CMake
          └─ cuda / corex → 声明扩展 fastcsmilu._C
              └─ setuptools 在构建扩展时调用 NativeBuild.build_extension()
                  ├─ 检查架构，定位 torch，计算输出文件名
                  ├─ cmake -S ... -B ... -D...    配置并生成工程
                  └─ cmake --build ...            编译并链接 _C
                      └─ setuptools 将扩展和 Python 文件打进 wheel
```

这里假设已经把 `FASTCSMILU_BUILD` 设成 `cuda`。命令末尾的 `-w dist/cuda` **只指定 wheel 的保存目录**。如果没设环境变量，直接运行这条命令会把纯 Python wheel 写到名叫 `cuda` 的目录里。

| 入口 | 如何选目标 | 未指定时 |
| --- | --- | --- |
| 直接执行 `python -m pip wheel ...` 或 `pip install ...` | [setup.py 第 12 行](../setup.py#L12) 读环境变量 | `python` |
| 执行 [scripts/build.sh](../scripts/build.sh#L11) | 脚本将第一个参数写入 `FASTCSMILU_BUILD`，覆盖已有值 | `corex`，需要 `COREX_ARCH` |
| 直接执行 `cmake -S . -B build` | CMake 需要 `-DFASTCSMILU_BUILD=...` 和其他配置 | 缺少目标时报错 |

### 为什么 setup.py 里看不到包名和版本？

[pyproject.toml](../pyproject.toml) 把静态配置单独列出。`[build-system]` 指定 setuptools 和 wheel，`[project]` 声明包名 `fastcsmilu`、版本 `0.1.0`、Python ≥ 3.10 和 torch ≥ 2.4，包发现规则收录 `fastcsmilu*`。原生扩展依赖本机环境，因此把动态判断留给 `setup.py`。

[MANIFEST.in](../MANIFEST.in) 负责将 CMake 脚本、头文件、`.cpp`、`.cu` 等纳入源码发行包（sdist），这样从源码包也能编译。安装已经构建好的原生 wheel 时，扩展已经在包内。

## 2. 逐段读 setup.py

### 第 1–14 行：确定项目根目录和构建模式

```python
ROOT = Path(__file__).resolve().parent
TARGET = os.getenv("FASTCSMILU_BUILD", "python").lower()
```

`__file__` 指向当前脚本。`resolve().parent` 得到含顶层 `CMakeLists.txt` 的绝对目录，后面传给 `cmake -S`。`lower()` 让 `CUDA` 和 `cuda` 进入同一分支。合法值只有以下三种。

| TARGET | 是否构建扩展 | 架构来源 | 加载成功后的 `compiled_arch` |
| --- | --- | --- | --- |
| `python` | 否 | 无需指定 | 干净安装时为 `None` |
| `cuda` | 是 | 优先读取 `CMAKE_CUDA_ARCHITECTURES`，否则查询当前 GPU | `"cuda"` |
| `corex` | 是 | `COREX_ARCH` 必须是 `ivcore11` 或 `ivcore30` 中的一个 | 对应的架构字符串 |

Triton 代码是 Python 包的一部分。安装兼容的 Triton 后，运行时选中该后端才会导入相应实现，因此这里没有 `FASTCSMILU_BUILD=triton` 选项。

### 先跳到第 50–53 行：谁调用 NativeBuild？

```python
setup(
    ext_modules=[] if TARGET == "python" else [Extension("fastcsmilu._C", [])],
    cmdclass={"build_ext": NativeBuild},
)
```

这里有两处空列表，含义不同。

- `ext_modules=[]` 表示这个包没有待构建的扩展。即使注册了 `NativeBuild`，也没有扩展交给它处理。
- `Extension("fastcsmilu._C", [])` 声明了一个扩展，第二个参数是交给 setuptools 的源文件列表。项目把实际源文件集中列在 CMake 的 `add_library` 里。
- `cmdclass` 将 setuptools 的 `build_ext` 命令换成自定义子类。类只重写 `build_extension(self, ext)`，沿用父类的扩展遍历、文件命名等逻辑。

所以阅读顺序可以从第 12 行跳到第 51 行，确认存在扩展后再回到第 18 行。类定义本身不会启动编译。

### 第 17–29 行：从当前环境读取 PyTorch 和架构

`import torch` 放在 `build_extension` 内。纯 Python 打包不需要这一步，使用包时仍需要 torch。原生构建时，脚本要读取当前 torch 的安装目录、ABI 设置，有时还要访问 GPU。

- **CoreX** 直接检查 `COREX_ARCH`，空值、其他架构或多架构列表都报错。即使设置了 `CMAKE_CUDA_ARCHITECTURES` 环境变量，这个分支也只读取 `COREX_ARCH`。
- **标准 CUDA** 优先采用显式架构。没提供时，`torch.cuda.get_device_capability()` 返回主次版本号，例如 `(8, 6)`，拼接成 `"86"`。这是 GPU 计算能力，不能用 CUDA Toolkit 的版本号代替。没有可见 GPU 的构建机需要显式指定目标，并准备匹配的 CUDA 工具链和 GPU 版 PyTorch。

原生构建命令使用两个独立的 pip 选项。`--no-build-isolation` 让构建过程使用当前环境中已安装的 torch、setuptools 和 wheel。项目的构建依赖列表没有 torch，隔离构建可能在第 19 行报错。`--no-deps` 让 pip 跳过项目依赖的解析与安装，适合已经配好厂商版 PyTorch 的环境。

### 第 31–34 行：分清三个路径

| 路径 | 由谁决定 | 本地构建示例 |
| --- | --- | --- |
| `build`，CMake 中间目录 | `self.build_temp / TARGET / arch` 的路径拼接 | `build/temp.win-amd64-cpython-313/Release/cuda/120/` |
| `output`，扩展文件完整路径 | `self.get_ext_fullpath(ext.name)` 再转绝对路径 | `build/lib.win-amd64-cpython-313/fastcsmilu/_C.cp313-win_amd64.pyd` |
| wheel 文件目录 | pip 的 `-w` | `dist/cuda/` |

第一处放 `CMakeCache.txt`、生成的工程和中间文件。第二处是 setuptools 收集成品的位置，脚本会提前创建父目录。第三处存放可安装的归档文件。

假设 CUDA 架构列表为 `"80;86"`，`arch.replace(";", "_")` 只会把目录名变成 `80_86`，传给 CMake 的值仍是 `80;86`。不同架构能分开缓存，但相同架构换了 torch 或编译器仍可能命中旧缓存。

### 第 35–47 行：两次 subprocess.run

第一次运行 CMake 完成配置和工程生成。`-S` 指向源码目录，`-B` 指向构建目录，`-D名称=值` 设置 CMake 变量。下表逐项对应脚本中的 `args`。

| CMake 变量 | Python 侧来源 | 在本项目中的用途 |
| --- | --- | --- |
| `CMAKE_BUILD_TYPE` | 固定 `Release` | 单配置生成器的构建类型 |
| `FASTCSMILU_BUILD` | `TARGET` | 选择 CoreX 或标准 CUDA 工具链 |
| `CMAKE_CUDA_ARCHITECTURES` | `arch` | CUDA 架构列表，或交给 CoreX 脚本检查的单个架构名 |
| `Python_EXECUTABLE` | `sys.executable` | 让 CMake 以运行打包脚本的 Python 为查找依据 |
| `TORCH_ROOT` | `Path(torch.__file__).resolve().parent` | 拼出当前 torch 的头文件与库目录 |
| `TORCH_ABI` | `int(torch._C._GLIBCXX_USE_CXX11_ABI)` | 将 torch 的 libstdc++ ABI 选择传给编译器 |
| `EXTENSION_PATH` | `output` | 约定扩展最终的完整文件名和目录 |

第二次执行的命令等价于 `cmake --build <构建目录> --config Release --parallel 2`。Visual Studio 等多配置生成器在这一步用 `--config` 选择 Release。`MAX_JOBS` 覆盖默认并行度 2。两次调用都设置了 `check=True`，前一步返回非零退出码就会中止。遇到 `CalledProcessError` 时，向上找第一条 CMake、编译器或链接器错误通常更有用。

## 3. 逐段读 CMakeLists.txt

### 第 1–7 行：先选编译器，再启用语言

```cmake
cmake_minimum_required(VERSION 3.25)
if(FASTCSMILU_BUILD STREQUAL "corex")
  include(cmake/CoreX.cmake)
elseif(NOT FASTCSMILU_BUILD STREQUAL "cuda")
  message(FATAL_ERROR "Use FASTCSMILU_BUILD=corex or cuda via setup.py")
endif()
project(FastCsmIlu LANGUAGES CXX CUDA)
```

`STREQUAL` 做字符串比较。这里只接受两个原生目标，因为 `python` 路径在 setuptools 层已经结束。`project(... LANGUAGES CXX CUDA)` 会启用两种语言并开始确定编译器，所以 CoreX 的配置必须提前执行。

[cmake/CoreX.cmake](../cmake/CoreX.cmake) 做了四件事。

1. 用正则 `^ivcore(11|30)$` 再次检查单一架构，防止直接配置 CMake 时绕过 Python 校验。
2. 在 `COREX_HOME/bin`、`COREX_SDK_DIR/bin` 和两个预设目录 `/usr/local/corex/bin`、`/opt/sw_home/local/bin` 中寻找 `clang++`。`NO_DEFAULT_PATH` 限定搜索范围，`REQUIRED` 表示找不到就停止。
3. 从找到的编译器路径向上推导 `COREX_ROOT`，把 `CMAKE_CXX_COMPILER` 和 `CMAKE_CUDA_COMPILER` 都设为这份 `clang++`。
4. 用 `CMAKE_CUDA_COMPILER_FORCED` 跳过常规 CUDA 编译器可用性测试，将 `CMAKE_CUDA_RUNTIME_LIBRARY` 设为 `NONE`，关闭 CMake 对标准 CUDA 运行库的自动选择。运行时仍依赖匹配的 CoreX 环境。

这解释了为什么天数路径也写 `LANGUAGES CXX CUDA`。两条路径复用同一份 `.cu` 文件，处理文件的编译器和选项由构建目标决定。

### 第 9–13 行：定义模块、源码和头文件

```cmake
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
add_library(_C MODULE csrc/bindings/normalization.cpp csrc/normalization/rms_norm.cu)
```

`Interpreter` 查找解释器，`Development.Module` 提供构建 Python 扩展所需的开发组件。第 13 行链接导入目标 `Python::Module`，将对应的头文件目录、平台所需的链接配置应用到 `_C`。`MODULE` 表示供运行时动态加载的模块。

| 文件 | 对构建和调用的贡献 |
| --- | --- |
| [normalization.cpp](../csrc/bindings/normalization.cpp) | 包含 `Python.h`、ATen 和 C10 头文件。校验 Tensor、切换设备、分配输出、取得当前流，并注册算子和模块初始化函数 |
| [rms_norm.h](../include/fastcsmilu/rms_norm.h) | 声明 `DType` 和 `launch_rms_norm`，两边通过指针、尺寸、类型、流传参 |
| [rms_norm.cu](../csrc/normalization/rms_norm.cu) | 实现启动函数和模板内核，按 FP32、FP16、BF16 分派，每行使用一个 256 线程的 block |

头文件通过 `#include` 参与编译，所以 `add_library` 只列出两个需要独立编译的源文件。第 11–12 行把项目 `include/`、torch 的 `include/` 和 `include/torch/csrc/api/include/` 加入搜索范围。`PRIVATE` 表示这些配置用于构建当前目标，无需向其他目标传播。

### 第 14–18 行：链接 PyTorch 并对齐 ABI

```cmake
foreach(lib IN ITEMS c10 torch torch_cpu c10_cuda torch_cuda)
  find_library(${lib}_path NAMES ${lib} PATHS "${TORCH_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
  target_link_libraries(_C PRIVATE "${${lib}_path}")
endforeach()
```

把循环中的 `lib` 换成 `torch_cuda`，嵌套变量就容易理解了。

1. `${lib}_path` 展开成变量名 `torch_cuda_path`。
2. `find_library` 在当前 torch 的 `lib/` 下查找库，并将完整路径记入这个变量。本地 Windows 构建找到的是 `torch/lib/torch_cuda.lib`。
3. `${${lib}_path}` 再取这个变量的值，把实际文件路径传给链接器。

同一循环为五个库执行上述操作。绑定代码会用到 Tensor、算子注册、设备和流管理等主机端功能，所以构建 GPU 算子也会链接 `torch_cpu` 等基础库。两个原生目标都要求这五个库存在。只安装 CPU 版 torch 时，应先检查是否缺少 `c10_cuda` 或 `torch_cuda`。

第 18 行将 `TORCH_ABI` 写入编译宏 `_GLIBCXX_USE_CXX11_ABI`。ABI 是编译后二进制之间传递对象、解析符号的约定。使用 GNU libstdc++ 时，这个宏决定部分标准库类型使用哪套 ABI，需要与 torch 匹配。第 40 行的 C++20 控制语言标准，两者解决不同问题。MSVC 运行库兼容性另由 Windows 分支处理。

### 第 19–30 行：同一组源文件如何适配两类 GPU？

| 配置项 | CoreX | 标准 CUDA |
| --- | --- | --- |
| 额外头文件目录 | `${COREX_ROOT}/include` | `${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}` |
| `.cu` 编译 | CoreX clang++，追加 `-x ivcore -O3` | 由 CMake 配置的 CUDA 工具链处理 |
| 普通 `.cpp` 编译 | 额外定义 `__ILUVATAR__` | 沿用标准分支配置 |
| `FASTCSMILU_ARCH` 字符串宏 | `"ivcore11"` 或 `"ivcore30"` | 固定为 `"cuda"` |

以第 21 行的生成器表达式为例。

```cmake
target_compile_options(_C PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-x;ivcore;-O3>")
```

内层 `$<COMPILE_LANGUAGE:CUDA>` 判断当前编译的源文件语言。条件成立时，外层表达式产生三个参数 `-x`、`ivcore` 和 `-O3`。这使 `.cu` 使用 ivcore 模式，同时避免将该模式传给普通 C++ 文件。

第 25 行反过来只给 C++ 文件补上 `__ILUVATAR__`。根据源码注释，CoreX PyTorch 用这个宏选择 C10 的 ABI，普通 C++ 编译不会自动获得设备编译模式下的宏。这一步让绑定代码按厂商 PyTorch 的约定编译。

**编译目标与模块标签可以不同。** 本地已有的 `CMakeCache.txt` 记录了 `CMAKE_CUDA_ARCHITECTURES=120`，生成的 `_C.vcxproj` 中有 `--generate-code=arch=compute_120,code=[compute_120,sm_120]`，同时定义了 `FASTCSMILU_ARCH="cuda"`。前者决定生成什么 GPU 代码，后者决定 Python 读到什么字符串。因此，不能从 `compiled_arch == "cuda"` 推断这个 wheel 覆盖了哪些计算能力。

### 第 31–36 行：Windows / MSVC 专用配置

| 配置 | 作用 |
| --- | --- |
| `/bigobj` | 允许单个目标文件包含更多节，适合大量模板实例化 |
| `/permissive-`、`/Zc:__cplusplus` | 加强 C++ 标准一致性，让 `__cplusplus` 反映所选标准 |
| `NOMINMAX`、`WIN32_LEAN_AND_MEAN` | 避免 Windows 的 `min/max` 宏冲突，减少不必要的 Windows 头文件 |
| `/NODEFAULTLIB:LIBCMT` | 排除默认静态 MSVC C 运行库，使链接与 PyTorch 使用的动态 MSVC 运行库保持一致 |

前三个斜杠开头的编译选项通过 `COMPILE_LANGUAGE:CXX` 限定到 C++ 源文件。最后一项作用于链接阶段。即使 CUDA runtime 使用静态链接，MSVC C 运行库仍可采用动态链接。

### 第 37–43 行：让 Python 找到最终文件

假设 `EXTENSION_PATH` 为 `.../fastcsmilu/_C.cp313-win_amd64.pyd`，`get_filename_component` 将它拆成目录 `out_dir` 和带后缀的文件名 `out_name`。

- `CXX_STANDARD 20` 和 `CUDA_STANDARD 20` 为两种语言请求 C++20。两个 `STANDARD_REQUIRED YES` 要求满足指定标准，避免自动降级。
- `OUTPUT_NAME` 采用完整的 `out_name`，`PREFIX ""` 和 `SUFFIX ""` 关闭默认前后缀，防止重复追加 `lib`、`.so` 或 `.dll`。
- `LIBRARY_OUTPUT_DIRECTORY` 和 `LIBRARY_OUTPUT_DIRECTORY_RELEASE` 都指向 `out_dir`，包括 Visual Studio 的 Release 配置，避免产物再嵌套一层配置目录。
- `BUILD_WITH_INSTALL_RPATH ON` 让构建产物直接使用指定的安装 RPATH。在支持 `$ORIGIN` 的 Linux 动态加载器中，`$ORIGIN/../torch/lib` 表示从扩展所在的 `fastcsmilu/` 目录退一级，再进入同级的 `torch/lib/`。Windows 加载 DLL 时不使用这条 ELF 路径规则。

到这里，CMake 已经将模块写到 setuptools 预期的位置，整个流程不需要单独执行 `cmake --install`。

## 4. 安装后，Python 如何调用到 GPU 内核？

本地已有的两个 wheel 提供了一个直观的对照。两者都含有 `fastcsmilu/backends/triton/normalization.py` 和参考实现。

| wheel | 包内的原生模块 |
| --- | --- |
| `fastcsmilu-0.1.0-py3-none-any.whl` | 无 |
| `fastcsmilu-0.1.0-cp313-cp313-win_amd64.whl` | `fastcsmilu/_C.cp313-win_amd64.pyd` |

注意三个名字各有用途。`_C` 是 CMake 的目标名，`fastcsmilu._C` 是 Python 的导入名，`fastcsmilu::rms_norm` 是注册到 PyTorch 的算子名。

**导入阶段**　[fastcsmilu/_extension.py](../fastcsmilu/_extension.py) 先导入 torch，再通过 `find_spec` 检查扩展。找到后导入 `_C`，此时会发生两件事。

1. [normalization.cpp](../csrc/bindings/normalization.cpp#L42) 的 `TORCH_LIBRARY_FRAGMENT` 定义算子签名，`TORCH_LIBRARY_IMPL(..., CUDA, ...)` 将 CUDA 实现注册给 PyTorch。
2. Python 调用 `PyInit__C()` 创建模块，并通过 `PyModule_AddStringConstant` 暴露 `_C.arch`。Python 再把它赋给 `compiled_arch`。若 torch 提供了非空的 `corex_arch`，两者不匹配就会报错。

加载成功后还会注册 FakeTensor 实现，允许图捕获等场景在没有真正运行内核时推导输出信息。找不到扩展时，`has_native=False`，`compiled_arch=None`。如果找到了文件但动态加载失败，异常会直接抛出。

**执行阶段**　[公开接口](../fastcsmilu/ops/normalization.py#L32) 完成输入检查并调用[后端选择器](../fastcsmilu/dispatch/__init__.py#L24)。显式选择原生后端时，执行路径如下。

```text
fastcsmilu.ops.rms_norm(x, weight, backend="cuda")
  → 使 x 和 weight 连续
  → torch.ops.fastcsmilu.rms_norm(x, weight, eps)
  → fastcsmilu::rms_norm                  C++ 处理 Tensor 和当前流
  → launch_rms_norm                       按 dtype 选模板
  → rms_norm<T><<<rows, 256, 0, stream>>> GPU 执行计算
```

这也解释了两个常见问题。第一，算子通过 PyTorch 注册，调用入口是 `torch.ops.fastcsmilu.rms_norm`，模块 `_C` 本身没有导出同名 Python 方法。第二，CoreX 使用 CUDA 兼容的分派路径，构建时选择 `corex`，运行时显式选择原生后端仍写 `backend="cuda"`。

## 5. 构建和验证

先在目标环境安装与硬件匹配的 PyTorch。原生构建还要准备 setuptools ≥ 68、wheel、CMake ≥ 3.25、Python 开发头文件、支持 C++20 的编译器及相应 GPU 工具链。以下命令从仓库根目录执行，按环境选择一组。

### Windows / 标准 CUDA

```powershell
$env:FASTCSMILU_BUILD = "cuda"
$env:MAX_JOBS = "2"
# 当前 GPU 不可见时，根据实际目标显式指定，例如计算能力 8.6
# $env:CMAKE_CUDA_ARCHITECTURES = "86"
python -m pip wheel --no-build-isolation --no-deps . -w dist/cuda
```

### Linux / CoreX

```bash
export COREX_HOME=/usr/local/corex
export COREX_ARCH=ivcore11
bash scripts/build.sh corex
```

路径与架构按目标机调整。项目 [README](../README.md) 记录了 ivcore11 的实机验证，ivcore30 是脚本接受的配置，尚无该架构的实机验证记录。两个架构应分目录保存 wheel，现有文件名没有编码 CoreX 架构。

### 仅安装 Python 代码

在未设置 `FASTCSMILU_BUILD` 的新终端中执行 `python -m pip install --no-deps -e .`。若沿用上面的 PowerShell 会话，先执行 `$env:FASTCSMILU_BUILD = "python"`。开发目录曾原地构建过扩展时，还要留意残留的 `_C*.pyd` 或 `_C*.so`。

### 怎样确认原生扩展真的运行了？

构建 wheel 只生成文件。用 `python -m pip install --no-deps --force-reinstall <本次生成的.whl路径>` 安装所选文件，再切换到仓库外，避免源码目录遮蔽已安装的包。以下验证用于有可用 GPU 的原生环境。

```python
import torch
import fastcsmilu as fc

print(fc.__file__, fc.has_native, fc.compiled_arch, fc.available_backends())
assert fc.has_native and torch.cuda.is_available()
x = torch.randn(8, 4096, device="cuda", dtype=torch.float16)
w = torch.ones(4096, device=x.device, dtype=x.dtype)
with torch.inference_mode():
    actual = fc.ops.rms_norm(x, w, backend="cuda")
    expected = fc.ops.rms_norm(x, w, backend="reference")
    torch.testing.assert_close(actual, expected)
```

`available_backends()` 只列候选后端。显式选择 `"cuda"` 可以避免 `"auto"` 在缺少原生扩展时改用其他可用实现，让验证结果明确对应到刚构建的模块。

## 6. 出现问题先查哪里？

| 现象 | 优先检查 |
| --- | --- |
| 生成了 `py3-none-any.whl`，预期却是原生包 | 检查构建进程的 `FASTCSMILU_BUILD`，确认没有只设置 `-w` |
| 在 `import torch` 时失败 | 核对执行 pip 的 Python 能否导入目标 torch，原生构建是否使用 `--no-build-isolation` |
| 找不到 CoreX clang++ | 查 `CoreX.cmake` 的限定目录。`COREX_HOME` 指向 SDK 根目录，脚本会自行追加 `bin` |
| 找不到 `torch_cuda` 或链接符号不匹配 | 查 `CMakeCache.txt` 中的 `TORCH_ROOT`、`TORCH_ABI`、五个 `*_path`，确认没有沿用旧环境 |
| 安装后 `compiled_arch` 为 `None` | 先看 `fc.__file__`，再看 wheel 内是否有 `fastcsmilu/_C*`，排除误导入源码包 |
| CoreX 报架构不匹配 | 比对 `COREX_ARCH`、已安装 wheel 的来源和 `torch.corex_arch`，为目标 GPU 重新构建 |

**以后新增算子时怎么改？** 如果复用同一个 `fastcsmilu._C`，通常保持 `setup.py` 不变。在 `CMakeLists.txt` 的 `add_library(_C MODULE ...)` 中加入新增的编译单元，再补齐 C++ 算子注册、Python 接口、FakeTensor 行为和测试。修改 `.cpp` 或 `.cu` 后，即便采用可编辑安装也要重新编译。只有新增独立的扩展模块或需要额外的构建参数时，才需要重新考虑 `setup.py` 与 CMake 的接口。
