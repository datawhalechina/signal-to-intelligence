# API 配置指南

在仓库根目录运行 `python -m pip install -e ".[llm]"`。远程调用会发送输入并可能计费；创建密钥前，先在服务商控制台核对模型权限、价格和数据保留政策。

<span id="api-提供商对比"></span>
<span id="deepseek"></span>
<span id="阿里云百炼"></span>
<span id="智谱-ai"></span>
<span id="openai--anthropic"></span>

## 获取 API 密钥

在所选服务商的控制台创建密钥。脚本使用下列服务代号和环境变量：

| 控制台 | `--provider` | 密钥变量 |
|---|---|---|
| [DeepSeek](https://platform.deepseek.com) | `deepseek` | `DEEPSEEK_API_KEY` |
| [阿里云百炼](https://bailian.aliyun.com) | `dashscope` | `DASHSCOPE_API_KEY` |
| [智谱 AI](https://open.bigmodel.cn) | `zhipu` | `ZHIPUAI_API_KEY` |
| [OpenAI](https://platform.openai.com) | `openai` | `OPENAI_API_KEY` |
| [Anthropic](https://console.anthropic.com) | `anthropic` | `ANTHROPIC_API_KEY` |

## 设置环境变量

在当前终端设置**所选服务**的变量。下面用 DeepSeek 演示，替换为自己的密钥：

```bash
export DEEPSEEK_API_KEY="your-key-here"
```

脚本读取进程环境变量；仅创建 `.env` 文件不会自动加载。密钥不得提交，也不要把包含密钥的终端输出贴到 Issue 或共享 Notebook。

<span id="代码示例"></span>
<span id="使用-deepseek"></span>
<span id="使用阿里云百炼"></span>
<span id="使用智谱-ai"></span>
<span id="使用-openai"></span>

## 运行第 5 章 API 实验

```bash
python code/ch05_llm_basics/llm_api_demo.py --provider deepseek
```

换服务时，同时替换上表中的变量名与命令里的服务代号。脚本优先使用 `--provider`，其次读 `LLM_PROVIDER`，两者都没设置时才用 `local`。凭据缺失或连接失败时停止，不切换服务。此脚本会发送多次请求；账号须有脚本所用模型的调用权限。

如需连接自己的兼容服务，先按[本地推理](B_local_inference.md#配置环境变量与运行第-5-章实验)确认地址和模型，再运行：

```bash
python code/ch05_llm_basics/llm_api_demo.py --provider local
```

## 常见问题

- **超时或连接失败：** 核对脚本实际选择的服务、接口地址和网络连通性。
- **密钥无效或无法调用模型：** 检查当前进程是否收到正确的变量，以及账户权限、模型权限和剩余配额。
- **只想离线学习：** 执行 `make run-exp-ch05`，不需要开通 API。
