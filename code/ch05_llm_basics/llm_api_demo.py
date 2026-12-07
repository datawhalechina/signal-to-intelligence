"""
第5章代码实验：LLM API 调用演示

本实验演示如何调用 LLM API，包括：
1. 基本的 API 调用
2. Prompt 工程
3. In-Context Learning
4. 多轮对话

通过 --provider 或 LLM_PROVIDER 选择服务；默认仅连接本地服务，不自动切换。
支持的服务：
  - 本地 OpenAI 兼容服务（llama.cpp / Ollama）：启动本地服务后配置 LOCAL_LLM_BASE_URL
  - DeepSeek：export DEEPSEEK_API_KEY="your-key"
  - 阿里云百炼（Qwen）：export DASHSCOPE_API_KEY="your-key"
  - 智谱 AI（GLM）：export ZHIPUAI_API_KEY="your-key"
  - Anthropic（Claude）：export ANTHROPIC_API_KEY="your-key"
  - OpenAI（GPT）：export OPENAI_API_KEY="your-key"

连接失败或缺少凭据时停止；远程调用前核对服务、模型、费用及数据使用条件。
"""

import argparse
import os

try:
    from openai import OpenAI
    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False


PROVIDERS = ("local", "deepseek", "dashscope", "zhipu", "openai", "anthropic")
REMOTE_SERVICES = {
    "deepseek": ("DEEPSEEK_API_KEY", "https://api.deepseek.com", "deepseek-chat"),
    "dashscope": ("DASHSCOPE_API_KEY", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
    "zhipu": ("ZHIPUAI_API_KEY", "https://open.bigmodel.cn/api/paas/v4", "glm-4-flash"),
    "openai": ("OPENAI_API_KEY", "https://api.openai.com/v1", "gpt-4o-mini"),
}


def get_client(provider=None):
    """Select exactly one service, without discovery requests or fallback."""
    provider = provider if provider is not None else os.environ.get("LLM_PROVIDER", "local")
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider; choose one of: {', '.join(PROVIDERS)}")
    if provider == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ValueError("anthropic requires ANTHROPIC_API_KEY")
        print("服务：anthropic；模型：claude-sonnet-4-6")
        return None, "anthropic"  # call_api uses the separate Anthropic SDK.
    if not _OPENAI_AVAILABLE:
        raise RuntimeError("Install API dependencies: python -m pip install -e '.[llm]'")
    if provider == "local":
        base_url = os.environ.get("LOCAL_LLM_BASE_URL") or os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434/v1"
        model = os.environ.get("LOCAL_LLM_MODEL") or os.environ.get("OLLAMA_MODEL") or "qwen2.5:7b"
        key = os.environ.get("LOCAL_LLM_API_KEY") or "local"
    else:
        key_name, base_url, model = REMOTE_SERVICES[provider]
        key = os.environ.get(key_name)
        if not key:
            raise ValueError(f"{provider} requires {key_name}")
    print(f"服务：{provider}；模型：{model}")
    return OpenAI(api_key=key, base_url=base_url), model


def call_api(client, model, messages, max_tokens=512):
    """统一的 API 调用接口，兼容 OpenAI 格式和 Anthropic 格式。"""
    if model == "anthropic":
        try:
            from anthropic import Anthropic
            ac = Anthropic()
            resp = ac.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=max_tokens,
                messages=messages
            )
            return resp.content[0].text
        except ImportError:
            raise RuntimeError("需要安装 anthropic 库：pip install anthropic")

    resp = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        messages=messages
    )
    return resp.choices[0].message.content


def demo_basic_api_call(client, model):
    """演示基本的 API 调用。"""
    print("=" * 50)
    print("演示1：基本的 API 调用")
    print("=" * 50)

    messages = [{"role": "user", "content": "什么是机器学习？用一句话解释。"}]
    print("问题：什么是机器学习？用一句话解释。")
    answer = call_api(client, model, messages)
    print(f"回答：{answer}\n")


def demo_prompt_engineering(client, model):
    """演示 Prompt 工程：对比模糊 Prompt 和清晰 Prompt 的差异。"""
    print("=" * 50)
    print("演示2：Prompt 工程")
    print("=" * 50)

    # 好的 Prompt：角色 + 任务 + 约束
    prompt = """你是一个专业的翻译。

将以下英文翻译成中文，保持原意：

"The quick brown fox jumps over the lazy dog"

请只返回翻译结果，不需要其他说明。"""

    print(f"Prompt：{prompt}\n")
    answer = call_api(client, model, [{"role": "user", "content": prompt}])
    print(f"回答：{answer}\n")


def demo_in_context_learning(client, model):
    """演示 In-Context Learning（Few-shot）。"""
    print("=" * 50)
    print("演示3：In-Context Learning（Few-shot）")
    print("=" * 50)

    prompt = """你是一个情感分类器。

示例：
- "这个产品很好用，我很满意。" → 正面
- "太差了，完全不值这个价格。" → 负面
- "一般般，没什么特别的。" → 中立

现在分类以下句子：
"这个服务很快，客服也很友好。"

请只返回分类结果（正面/负面/中立），不需要其他说明。"""

    print(f"Prompt（含 3 个示例）：\n{prompt}\n")
    answer = call_api(client, model, [{"role": "user", "content": prompt}])
    print(f"回答：{answer}\n")


def demo_multi_turn_conversation(client, model):
    """演示多轮对话。"""
    print("=" * 50)
    print("演示4：多轮对话")
    print("=" * 50)

    messages = [{"role": "user", "content": "什么是 Transformer？"}]
    print("用户：什么是 Transformer？")
    reply1 = call_api(client, model, messages)
    print(f"助手：{reply1}\n")

    messages.append({"role": "assistant", "content": reply1})
    messages.append({"role": "user", "content": "它与 RNN 有什么区别？"})
    print("用户：它与 RNN 有什么区别？")
    reply2 = call_api(client, model, messages)
    print(f"助手：{reply2}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=PROVIDERS,
                        help="Select one service; overrides LLM_PROVIDER (default: local).")
    args = parser.parse_args(argv)
    print("\n" + "=" * 50)
    print("第5章：LLM 基础 - API 调用演示")
    print("=" * 50 + "\n")

    try:
        client, model = get_client(args.provider)
        demo_basic_api_call(client, model)
        demo_prompt_engineering(client, model)
        demo_in_context_learning(client, model)
        demo_multi_turn_conversation(client, model)
    except Exception as e:
        print(f"\n所选服务调用失败：{type(e).__name__}")
        print("已停止，不切换到其他服务。核对 --provider、凭据、模型和服务状态。")
        print("配置说明：docs/appendix/B_api_configuration.md")
        return 1

    print("=" * 50)
    print("演示完成！")
    print("=" * 50)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
