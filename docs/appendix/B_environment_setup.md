# 环境配置指南 — 快速开始

## 选择运行方式

| 在哪里做实验 | 从哪里开始 |
|---|---|
| 本机 Python | 先查下方[系统要求](#系统要求)，再按[快速开始](#快速开始)安装和验证依赖。 |
| 远程 Notebook | 查[远程 Notebook](#colab-notebook-setup)说明安装与保存结果的步骤。 |
| <span id="容器运行"></span>容器 | 需要隔离环境时，用 [CPU 容器运行说明](../../deploy/README.md)。GPU 配置未验收。 |

只有所选实验需要真实模型时，再查 [API 配置](B_api_configuration.md)或[本地推理](B_local_inference.md)。

---

## 系统要求

**操作系统** — Linux / macOS / Windows (WSL2)  
**Python** — 3.10+ （推荐 3.11）  
**磁盘** — 为源码、Python 依赖、安装缓存与实验输出预留空间；真实模型和数据集按项目另外估算。

检查 Python：
```bash
python3 --version
```

---

## 快速开始

### 步骤 1：选择环境

先获取仓库并进入根目录；已有仓库时直接进入，不重复克隆：

```bash
git clone https://github.com/datawhalechina/signal-to-intelligence.git
cd signal-to-intelligence
```

**A. conda（推荐）**
```bash
conda create -n sti python=3.11 --no-default-packages -y
conda activate sti
pip install --upgrade pip setuptools wheel
```

**B. venv（标准 Python）**
```bash
python3 -m venv venv
source venv/bin/activate      # Linux/macOS
# venv\Scripts\Activate.ps1   # Windows
pip install --upgrade pip setuptools wheel
```

### 步骤 2：安装依赖
```bash
pip install -e .
```
安装核心依赖后，可运行第 1—8 章默认轻量实验。交互 Notebook、图论绘图、API、真实模型和公开数据项目按[代码指南](C_code_guide.md#依赖总览)另装可选依赖或准备数据；保存结果回放与重新推理分别按项目说明执行。

### 步骤 3：验证

先跑一个不需要模型权重或 API 的注意力示例：

```bash
python code/ch04_transformer/self_attention.py --output data/generated/quickstart/self_attention.png
```

看到终端输出 `output: (8, 32)` 并生成 `data/generated/quickstart/self_attention.png`，就可以开始学习对应章节。需要检查仓库改动时，再按[发布前检查](E_project_maintenance.md#发布前检查)运行测试。

---

## 接下来

- 📖 **开始学习** → [项目 README](https://github.com/datawhalechina/signal-to-intelligence/blob/main/README.md)
- 🧪 **运行实验** → [代码运行指南](C_code_guide.md)
- ❓ **遇到问题** → [常见问题](#常见问题) / [附录首页](README.md)

---

<span id="colab-notebook-setup"></span>
<span id="google-colab-免费-推荐"></span>
<span id="对比表"></span>

## 远程 Notebook

从 [Notebook 指南](../../notebooks/README.md#每份-notebook-实际包含什么)打开对应章节的 Colab 链接。先核对运行时、可用内存、磁盘和联网权限。

打开 Notebook 只载入单元格。每次开新会话时，在第一格之前新增一个单元，联网准备仓库和交互依赖：

```python
from pathlib import Path
import os
import subprocess
import sys

root = Path("/content/signal-to-intelligence")
if not root.exists():
    subprocess.run(
        ["git", "clone", "https://github.com/datawhalechina/signal-to-intelligence.git", str(root)],
        check=True,
    )
os.chdir(root)
subprocess.run([sys.executable, "-m", "pip", "install", "-e", ".[notebook]"], check=True)
```

准备完成后，从章节原有的第一个单元格执行。如果用的是空白 Notebook，可以用下列频谱例子验证安装；它不下载模型权重。

```python
from IPython.display import Image, display

subprocess.run([sys.executable, "code/ch01_dsp/fft_spectrum.py"], check=True)
display(Image('assets/ch01_fft_spectrum.png'))
```

在 Kaggle 等远程 Notebook 中也可复用准备单元，把 `root` 改为会话的可写路径。远程运行时看不到本机文件，需要上传或挂载后再使用。

会话结束前，下载要保留的 Notebook、图片、结果及运行配置，或复制到持久存储。会话中断后，先核对仓库目录、依赖和挂载是否还在，再从相应步骤恢复。运行真实模型前，从[项目索引](../../projects/README.md)查所选任务的设备、数据与权重要求。

## 常见问题

### 如何退出虚拟环境？
```bash
deactivate
```

### Windows 权限错误？
先核对目录读写权限、当前虚拟环境和具体报错，在有权限的项目目录安装。若是激活脚本被阻止，按本机策略处理，不默认要求管理员权限。

### 重新安装依赖？
```bash
pip install --force-reinstall -e .
```

### 有 GPU / 要用 API / 要云端？
见上方导航链接。

---

## 获取帮助

- 📖 [附录首页](README.md)
- 💻 [本地推理指南](B_local_inference.md)
- 📡 [API 配置指南](B_api_configuration.md)
- 🧪 [代码运行指南](C_code_guide.md)
