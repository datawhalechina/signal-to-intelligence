# 本地推理：加载、设备与运行检查

本指南说明怎样在本机运行已准备好的模型。首次安装见[环境配置](B_environment_setup.md)，下载、镜像、版本与文件校验统一见[模型获取](B_model_sources.md)。先从项目保存结果回放或小输入开始，再决定是否运行真实模型。

## GPU 加速（可选）

### 检查 GPU

```bash
nvidia-smi
```

记录设备型号、驱动与可用显存。该命令显示的 CUDA 支持信息不能代替当前 Python 环境中的 PyTorch 检查。

### 安装 GPU 版本 PyTorch

先确认项目锁定环境；新建环境时，按 [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/)选择操作系统、Python 和计算平台。不要仅按显卡系列复制固定 CUDA 安装命令，也不要为一个新实验覆盖仍需复现旧记录的环境。

### 验证 GPU 安装

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)"
```

需要 GPU 时检查可用性，再运行项目的小输入验证；使用 CPU 的项目不要求该值为 True。

<a id="显存需求速查" name="显存需求速查"></a>

## 估算权重载荷，再测运行内存

仅参数数据的近似字节数为“参数量 × 每参数位数 / 8”。例如 7B 参数按 16 位约为 14 GB（十进制），还未计入量化尺度、视觉编码器、KV cache、激活和运行时。

加载前记录磁盘、系统内存、可用显存、输入/输出长度、批大小与精度；加载后分别测量进程 RSS 和设备内存，见 [8.1 基线测量](../08_llm_engineering/04_evaluation_benchmark.md)。参数量或 GPU 型号不能单独决定模型是否可运行。

<a id="ollama-最简单的本地推理" name="ollama-最简单的本地推理"></a>

## Ollama 本地服务

安装方式见 [Ollama 官网](https://ollama.com)。模型标签、下载与摘要核对见[模型获取中的 Ollama 步骤](B_model_sources.md#ollama)。先启动服务并查看本地已有模型：

```bash
ollama serve
```

在另一个终端检查：

```bash
ollama list
```

若服务已经运行，无需重复启动。选择列表中已准备好的模型，将其名称设置为 `OLLAMA_MODEL`；下面的标签对应仓库 registry 中的示例，不要求额外下载该模型。

### 配置环境变量与运行第 5 章实验

```bash
export OLLAMA_BASE_URL=http://localhost:11434/v1
export OLLAMA_MODEL=qwen2.5:7b
python code/ch05_llm_basics/llm_api_demo.py --provider local
```

可选依赖为 `python -m pip install -e '.[llm]'`。脚本也识别 `LOCAL_LLM_BASE_URL` 与 `LOCAL_LLM_MODEL`，设置它们时优先于 Ollama 变量；需认证的兼容服务可设置 `LOCAL_LLM_API_KEY`。`--provider local` 固定该路径，连接失败时停止，不使用环境中的远程密钥。核对所配置地址确实指向预期服务，再检查模型和输出。API 的凭据管理见[API 配置](B_api_configuration.md)。

如果已有 llama.cpp 或其他兼容服务监听本机 8000 端口，可将 `LOCAL_LLM_BASE_URL` 设为 `http://localhost:8000/v1`，将 `LOCAL_LLM_MODEL` 设为服务实际加载的模型名，再用同一条 `--provider local` 命令连接。

## Hugging Face 本地推理

按项目说明安装所需可选依赖，并使用[模型获取指南](B_model_sources.md#hugging-face)准备好的固定版本目录。检查 tokenizer、chat template、架构与权重分片匹配；推理时记录设备、dtype、输入处理、解码与输出长度。

### 从具体项目选择运行入口

| 任务 | 入口与运行条件 |
|---|---|
| 文本提示与 LoRA | [日志分类项目](../../projects/prompt_comparison/README.md)，默认回放；真实运行另有显式参数 |
| 图文检索与生成 | [图文项目](../../projects/image_text_retrieval/README.md)，分别准备 CLIP、BLIP 或 Qwen 的锁定环境 |
| 音频与文本匹配 | [音频项目](../../projects/audio_event_detection/README.md)，真实编码器为可选路径 |
| 章节示意实验 | [代码指南](C_code_guide.md#代码实验清单)，按实际依赖选择 |

以上项目使用不同模型和版本，不以“装好 hf 依赖”保证全部兼容。需要参数更新时继续阅读[任务微调](../06_llm_applications/02_finetuning.md)，不要把推理入口当作训练脚本。

## 常见问题

### 服务连接失败

核对进程、端口、接口格式、环境变量优先级与模型名称。仅在可信本机使用无认证服务；远程访问增加认证和受控网络，不把接口直接暴露到公网。

### 模型下载很慢？

下载来源、镜像与断点恢复见[模型获取](B_model_sources.md#常见问题)，先保留同一 revision 和缓存目录。

### 显存不足？

先定位权重、KV cache 或输入峰值，再逐项调整批大小、输入输出上限、设备分配或后端支持的精度。对比结果需同时检查任务质量，见[模型压缩](../08_llm_engineering/01_quantization_distillation.md)。量化方案的格式检查见[模型获取](B_model_sources.md#量化模型)。

### 没有 GPU 能运行吗？

默认轻量实验与项目保存结果回放可用 CPU。真实模型能否在 CPU 上运行取决于格式、后端与内存，速度需实际测量；也可按任务选择 [API](B_api_configuration.md)。

## 获取帮助

从[附录首页](README.md)查找安装、下载、运行与维护的主要说明。

<details>
<summary>旧标题定位入口</summary>

<span id="本地推理指南"></span>
<span id="推理显存需求"></span>
<span id="消费级-gpu-对应方案"></span>
<span id="安装-ollama"></span>
<span id="运行模型"></span>
<span id="配置环境变量-可选"></span>
<span id="运行-ch05-实验"></span>
<span id="安装依赖"></span>
<span id="下载模型-推荐-qwen2-5-7b"></span>
<span id="推荐入门模型"></span>
<span id="运行-ch07-重度实验"></span>
<span id="ollama-启动失败"></span>

旧标题内容已按问题归入上方说明。返回[附录首页](README.md)选择当前入口。

</details>
