# 云端 Notebook 与远程运行

本指南说明如何在远程 Notebook 中运行本教程，以及怎样保存输出和应对会话中断。核心轻量实验可先使用 CPU；真实模型另需权重、依赖和足够的设备资源。

## Google Colab {#google-colab-免费-推荐}

从 [Google Colab](https://colab.research.google.com) 新建 Notebook，先查看运行时类型、可用内存和磁盘，再准备仓库。GPU 型号、可用时长与配额会变化，资源不保证持续可用，见 [Colab 官方 FAQ](https://research.google.com/colaboratory/faq.html)。

### 首次运行

在新的 Notebook 单元中运行：

```python
!git clone https://github.com/datawhalechina/signal-to-intelligence.git
%cd signal-to-intelligence
!python -m pip install -e . -q
!python code/ch01_dsp/fft_spectrum.py
```

仓库已有时直接进入其目录，不重复克隆。虚拟环境和安装范围见[环境配置](B_environment_setup.md)，完整实验入口与可选依赖见[代码指南](C_code_guide.md)。这组命令生成频谱图，不下载模型权重。

```python
from IPython.display import Image, display

display(Image('assets/ch01_fft_spectrum.png'))
```

完成标准：频谱图显示合成信号及其频率成分。需要核对该实验时运行 `!python -m pytest tests/test_ch01_dsp.py -q`；全量测试使用 `!make test`，以便先同步图片资源。

## Kaggle Notebooks {#kaggle-notebooks-免费-备选}

在 [Kaggle Notebooks](https://www.kaggle.com/code) 中创建 Notebook，检查网络设置、加速器、剩余配额和可写目录；按上面的首次运行步骤准备仓库。安装和下载前确认当前会话允许联网。

把要保留的图表、结果与环境记录写入平台允许导出的目录，按当前平台规则保存 Notebook 版本或下载输出。不把工作目录中的临时文件视为已持久保存，也不承诺固定 GPU 型号与使用时长。

## CNB 云原生开发环境 {#cnb-云原生开发环境-规划中-当前不可用}

本仓库没有经过验证的一键项目入口。使用云开发环境时，先核对镜像、CPU/GPU、磁盘、依赖与存储挂载，再按[环境配置](B_environment_setup.md)完成最小验证。

这里的 CNB 指云开发环境，不是 [Cloud Native Buildpacks](https://buildpacks.io/docs/)；后者是从源码构建容器镜像的工具链，见[容器指南](B_docker_cnb.md#cnb-cloud-native-buildpacks)。

## Docker：隔离运行环境 {#docker-本地隔离环境}

容器可运行在本机或已具备 Docker 条件的远程主机，不能替代 GPU、磁盘或平台授权。仓库镜像、CPU/GPU 启动命令、挂载与验证统一见[容器运行指南](B_docker_cnb.md#本仓库容器运行)。

## 按环境检查运行条件 {#对比表}

| 环境 | 开始前检查 | 需要保留的内容 |
|---|---|---|
| Colab | 当前运行时、网络、内存、磁盘与配额 | Notebook、图表、结果、依赖版本 |
| Kaggle | 网络与加速器设置、可写目录、会话限制 | Notebook 版本与可导出结果 |
| 云开发环境 | 项目入口、镜像、权限、资源与挂载 | 代码修改、输出、环境记录 |
| 自有远程主机/容器 | 主机资源、驱动、网络与存储权限 | 镜像/代码版本、挂载数据、测量条件 |

## 会话中断、持久化与文件传输 {#常见问题}

### Colab 超时怎么办？

将可重复运行的命令、配置和中间结果分开保存。会话中断后重新检查工作目录、依赖、权重缓存与挂载，再从已确认的步骤恢复。不要通过模拟交互规避平台限制。

### 如何在云端保存文件？

临时运行时中的文件可能随会话回收而丢失。Colab 可按需挂载个人 Drive，并只复制需要保留的结果：

```python
from google.colab import drive

drive.mount('/content/drive')
```

```python
from pathlib import Path
from shutil import copy2

target = Path('/content/drive/MyDrive/signal-to-intelligence-results')
target.mkdir(parents=True, exist_ok=True)
copy2('assets/ch01_fft_spectrum.png', target / 'ch01_fft_spectrum.png')
```

同时保存实验配置、代码版本、依赖版本和数据来源。API Key、个人数据与受限权重不写入公开 Notebook 或输出。

### 能运行第 7 章的重度实验吗？

先选定具体项目，再按项目 README 核对权重格式、模型版本、运行时、内存与磁盘。基础图文/音频实验和保存结果回放可用 CPU；真实推理要以实际环境测量为准，不能只按 GPU 名称或参数量判断。

### 云端访问本地文件？

本地路径不会自动出现在远程运行时。使用平台上传、受控存储挂载或文件传输；检查目标路径、文件哈希、访问权限和许可后再运行。

## 第 5 章离线练习与可选 API {#工作流示例-colab-中学习第-5-章}

准备仓库后，可先运行离线实验：

```python
!python code/ch05_llm_basics/bpe_tokenization.py
!python -m pytest tests/test_ch05_llm_basics.py -q
```

API 为可选路径。依赖、凭据注入和实际调用见[API 配置](B_api_configuration.md)，密钥使用平台的私密配置功能或当前会话的安全输入，不写入 Notebook 源码。

## 获取帮助

从[附录首页](README.md)按任务选择环境、运行、模型获取或故障排查入口。

<details>
<summary>旧标题定位入口</summary>

<span id="云端部署指南"></span>
<span id="特点"></span>
<span id="快速开始"></span>
<span id="完整工作流"></span>
<span id="注意事项"></span>
<span id="特点-1"></span>
<span id="快速开始-1"></span>
<span id="特点-2"></span>
<span id="启用前仍需完成"></span>
<span id="cpu-版本"></span>
<span id="gpu-版本"></span>
<span id="详见"></span>

旧标题内容已按问题归入上方说明。返回[附录首页](README.md)选择当前入口。

</details>
