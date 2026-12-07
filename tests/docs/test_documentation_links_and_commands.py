"""Check source Markdown links and documented command targets."""

import ast
import re
import shlex
import subprocess
from pathlib import Path
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
LINK_PATTERN = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


def markdown_files():
    yield ROOT / "README.md"
    yield from DOCS.rglob("*.md")
    yield ROOT / "notebooks/README.md"
    yield from (ROOT / "projects").rglob("*.md")


def local_target_candidates(source: Path, raw_target: str):
    target = raw_target.strip().strip("<>")
    if not target or target.startswith("#"):
        return []
    if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.IGNORECASE):
        return []

    path_part = unquote(target.split("#", 1)[0].split("?", 1)[0])
    if not path_part:
        return []

    if path_part.startswith("/"):
        relative = path_part.removeprefix("/")
        if relative.startswith(("assets/", "diagrams/")):
            base = DOCS / "public" / relative
        else:
            base = DOCS / relative
    else:
        base = source.parent / path_part

    candidates = [base]
    if not base.suffix:
        candidates.extend([base.with_suffix(".md"), base / "index.md", base / "README.md"])
    return candidates


def prose_lines(text):
    """Ignore fenced code while keeping original line numbers for diagnostics."""
    fence = None
    for number, line in enumerate(text.splitlines(), 1):
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if fence is None:
            if marker:
                fence = marker[1]
            else:
                yield number, line
        elif marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence) and not marker[2].strip():
            fence = None


def test_local_markdown_links_resolve_to_files_or_routes():
    broken = []
    seen = set()
    for source in markdown_files():
        if not source.is_file() or source in seen:
            continue
        seen.add(source)
        text = source.read_text(encoding="utf-8")
        for line_number, line in prose_lines(text):
            for raw_target in LINK_PATTERN.findall(line):
                candidates = local_target_candidates(source, raw_target)
                if candidates and not any(candidate.exists() for candidate in candidates):
                    broken.append(
                        f"{source.relative_to(ROOT)}:{line_number} -> {raw_target}"
                    )
    assert broken == []


def test_link_scan_skips_code_fences_without_hiding_prose_links():
    source = "\n".join([
        "[first](first.md)", "```python", "demo['main'](['--provider', 'deepseek'])",
        "```", "[second](second.md)", "~~~~markdown", "[code](not-a-link.md)",
        "~~~", "[still code](not-a-link-either.md)", "~~~~", "[third](third.md)",
    ])
    links = [(number, LINK_PATTERN.findall(line)) for number, line in prose_lines(source)]
    assert links == [(1, ['first.md']), (5, ['second.md']), (11, ['third.md'])]


EXPLICIT_ANCHOR = re.compile(r'^<(?P<tag>a|span) id="([^"]+)"(?: name="([^"]+)")?></(?P=tag)>$')


def test_source_headings_do_not_expose_site_only_anchor_syntax_on_github():
    site_only = re.compile(r"^ {0,3}#{1,6}\s+.*\{#[^}]+\}\s*$")
    findings = []
    for path in DOCS.rglob("*.md"):
        if any(part in {".vitepress", "node_modules"} for part in path.relative_to(DOCS).parts):
            continue
        for line_number, line in prose_lines(path.read_text(encoding="utf-8")):
            if site_only.search(line):
                findings.append((path.relative_to(ROOT), line_number, line))
    assert not findings


def test_published_heading_fragments_survive_title_edits():
    expected = {
        "00_introduction/01_overview.md": (
            "全书概览", "完成一章的判断标准", "为什么从-llm-重新理解信息处理",
            "方法发生了什么变化", "llm-为什么能复用到多种任务", "为什么现在适合系统学习",
            "模型怎样进入工程系统", "与前置算法的连接", "卷积与注意力", "频率表示与位置编码",
            "lms、sgd-与-adam", "lmssgd-与-adam", "带着哪些问题学习",
        ),
        "00_introduction/02_learning_plan.md": (
            "学习路径", "学习计划-task-0–6", "快速通道", "完整路径", "每章怎么学",
        ),
        "00_introduction/03_how_to_use_this_tutorial.md": (
            "模型架构与工具链选择", "工具链选择决策表", "按输出任务预览模型结构", "模型选择检查表",
            "本地运行", "运行条件", "各章实验需要哪些运行条件", "按运行方式准备数据、依赖和权限",
        ),
        "01_dsp/README.md": ("最低实践任务",),
        "01_dsp/03_filters.md": ("为什么重要",),
        "01_dsp/05_random_signals.md": ("定义", "为什么重要", "定义-1", "为什么重要-1"),
        "01_dsp/07_signal_estimation.md": ("原理", "原理-1", "原理-2"),
        "01_dsp/extensions/subspace_frequency_estimation.md": (
            "music算法-multiple-signal-classification",
            "esprit算法-estimation-of-signal-parameters-via-rotational-invariance-techniques",
        ),
        "01_dsp/extensions/estimation_bounds.md": ("定义", "接近crb的条件"),
        "02_optimization/extensions/advanced_optimization.md": (
            "e2-7-分布式训练的优化边界", "e2-8-llm-训练中的检查表",
            "数据并行", "张量、流水线与参数分片", "联邦学习",
        ),
        "02_optimization/extensions/convex_analysis.md": ("凸集", "凸函数", "对偶问题"),
        "02_optimization/extensions/tree_data_structures.md": (
            "扩展-树数据结构基础", "树的基本概念", "什么是树", "决策树的树结构",
            "树的遍历与预测", "预测过程", "树的遍历方法", "二叉树", "二叉树的定义",
            "决策树与二叉树", "树的复杂度分析", "构建树的时间复杂度", "查询树的时间复杂度",
            "空间复杂度", "树的递归实现", "节点定义", "递归构建", "递归预测", "树的剪枝",
            "为什么需要剪枝", "剪枝方法", "相关资源", "文件位置", "相关主文档",
            "相关扩展文档", "代码实验", "后续阅读建议",
        ),
        "02_optimization/extensions/operations_research_basics.md": (
            "扩展-运筹学基础", "为什么需要运筹学视角", "资源分配-线性规划",
            "离散决策-整数规划", "序列决策-动态规划", "排队论-吞吐、等待和服务率",
            "约束优化-质量、成本、延迟的取舍", "和深度学习优化的区别", "和第-8-章的连接",
        ),
        "04_transformer/04_architecture.md": ("three-position-block",),
        "04_transformer/extensions/attention_variants.md": (
            "e4-2-相似度与掩码", "e4-8-如何选择", "最低实践任务",
        ),
        "05_llm_basics/extensions/llm_training_details.md": (
            "数据到-batch", "因果语言建模目标", "一次训练更新", "训练监控", "常见失败",
            "历史案例-哪些训练条件同时发生变化", "能力变化与阈值", "与后续训练阶段的边界",
        ),
        "05_llm_basics/extensions/information_theory_basics.md": ("_5-0-信息论基础",),
        "05_llm_basics/extensions/inference_optimization.md": (
            "prefill-与-decode", "kv-cache", "flash-attention", "长上下文", "权重量化", "最小性能记录",
        ),
        "05_llm_basics/01_pretraining.md": ("check-loss-and-generation", "prefix-temperature-practice"),
        "05_llm_basics/05_rl_alignment.md": ("如何评估对齐训练",),
        "05_llm_basics/06_evaluation.md": ("按知识、解题、代码、指令与安全任务组织评测",),
        "05_llm_basics/extensions/evaluation_survey.md": (
            "根据目标任务选择样本和评分方法", "数据污染与切分", "自动指标", "人工比较",
            "llm-as-judge", "运行指标", "最小评估记录", "常见评测类型",
        ),
        "06_llm_applications/01_prompt_engineering.md": ("进阶阅读",),
        "06_llm_applications/03_rag.md": ("rag-vs-微调-如何选择",),
        "06_llm_applications/05_system_design.md": (
            "prompt、微调、rag-和-agent-分别改变什么", "技术路线选择", "决策树", "常用方法对比",
            "三种架构模式", "模式一-简单问答", "模式二-rag-问答", "模式三-agent-工作流",
            "实战案例", "案例1-企业客服机器人", "案例2-代码生成助手", "案例3-数据分析助手",
            "把模型与部署需求交给工程评估", "决策检查清单", "示例-用假设配置比较应用路线与成本",
            "本节小结",
        ),
        "06_llm_applications/extensions/rag_advanced.md": ("最低实践任务",),
        "06_llm_applications/extensions/agent_advanced.md": (
            "扩展-agent-框架深度", "概览", "工具定义规范", "标准格式", "工具调用可靠性",
            "react-模式详解", "多步推理控制", "循环终止条件", "错误恢复", "并行工具调用",
            "记忆系统", "agent-框架选型", "成本与延迟控制", "推荐论文", "常见坑与解决方案",
            "agent-质量评估",
        ),
        "06_llm_applications/extensions/finetuning_advanced.md": (
            "扩展-微调工程实践", "概览", "数据准备", "数据格式", "数据质量检查",
            "数据增强", "数据规模实验", "主流微调工具", "peft-hugging-face",
            "llama-factory", "unsloth", "工具选型建议", "训练配置参考", "关键超参数",
            "训练监控", "评估与合并", "评估微调效果", "合并-lora-权重",
            "常见坑与避坑指南", "后续步骤",
        ),
        "06_llm_applications/extensions/prompt_search.md": (
            "self-consistency-自洽性", "tree-of-thought-思维树", "用固定预算比较搜索是否值得",
        ),
        "07_multimodal_llm/README.md": ("进阶-用配对数据训练小投影器",),
        "07_multimodal_llm/04_high_resolution.md": ("clip-input-budget", "generation-budget-case"),
        "07_multimodal_llm/05_applications.md": ("caption-replay", "blip-input-detail"),
        "07_multimodal_llm/extensions/multimodal_applications_advanced.md": (
            "扩展-多模态系统组合", "多模态-rag", "ocr-与多模态模型的组合", "视觉-agent",
            "图像尺寸与资源控制", "零样本图像分类提示", "最小系统评测",
            "文档、图表与多语言任务的迁移练习", "示意-整理文档、图表和多语言任务的评测流程",
        ),
        "07_multimodal_llm/extensions/multimodal_training_details.md": (
            "对比学习目标", "数据管线", "视觉表示如何接入语言模型", "分阶段训练", "评测拆分",
        ),
        "08_llm_engineering/04_evaluation_benchmark.md": ("_8-4-评估与基准",),
        "08_llm_engineering/01_quantization_distillation.md": ("_8-1-模型压缩-量化、剪枝与蒸馏",),
        "08_llm_engineering/03_cost_optimization.md": ("_8-3-成本优化",),
        "08_llm_engineering/06_edge_multimodal_deployment.md": (
            "_8-6-端侧多模态-表示效率的联合验收",
            "进阶任务-把表示压缩与模型精度一起验收",
            "clip-input-budget-resources", "generation-budget-resources",
        ),
        "08_llm_engineering/extensions/inference_deployment.md": (
            "固定工作负载与高精度基线", "比较量化与推理后端",
            "增加负载后同时比较吞吐与排队延迟", "用同一流量估算-api-与自部署费用",
        ),
        "08_llm_engineering/extensions/operations_research_serving.md": (
            "llm-serving-as-operations-research", "为什么需要运筹学视角",
            "请求排队-延迟不只来自模型计算", "批处理调度-吞吐和延迟的交换",
            "路由-把请求分给合适的模型", "缓存-用命中率换成本和延迟",
            "容量规划-为峰值而不是平均值设计", "slo-与成本优化", "和第-8-章主线的关系",
        ),
        "appendix/README.md": (
            "查公式、补前置与辨析术语", "安装环境与运行实验",
            "使用远程或隔离环境", "使用-api、本地模型与外部数据", "参与贡献与查看审核记录",
            "🎯-快速决策树-选择你的路径", "📚-完整文档列表", "💡-建议阅读顺序",
        ),
        "appendix/B_environment_setup.md": ("colab-notebook-setup", "google-colab-免费-推荐", "对比表"),
        "appendix/B_local_inference.md": ("ollama-最简单的本地推理", "显存需求速查"),
    }
    for relative, fragments in expected.items():
        text = (DOCS / relative).read_text(encoding="utf-8")
        anchors = [match.groups()[1:] for _, line in prose_lines(text)
                   if (match := EXPLICIT_ANCHOR.fullmatch(line.strip()))]
        for fragment in fragments:
            names = [name for anchor, name in anchors if anchor == fragment]
            assert names in ([None], [fragment]), (relative, fragment, names)


def test_optional_topics_link_to_their_reference_lessons():
    routes = {
        "01_dsp/extensions/window_and_filter_design.md": ("../03_filters.md", "../04_time_freq.md"),
        "03_deep_learning_fast/extensions/deep_learning_theory.md": (
            "../01_why_deep_learning.md#实验-区分函数表示、训练预算与拟合误差",
        ),
        "04_transformer/extensions/attention_variants.md": (
            "../01_attention.md", "../03_positional_encoding.md",
        ),
        "06_llm_applications/extensions/rag_advanced.md": (
            "../../05_llm_basics/extensions/evaluation_survey.md#数据污染与切分",
        ),
        "07_multimodal_llm/extensions/multimodal_applications_advanced.md": (
            "../04_high_resolution.md",
            "../../06_llm_applications/extensions/agent_advanced.md",
            "../../08_llm_engineering/extensions/inference_deployment.md",
            "../../../assets/ch07_case_studies.png",
        ),
        "08_llm_engineering/extensions/hardware_acceleration_and_conversion.md": (
            "../04_evaluation_benchmark.md", "inference_deployment.md",
        ),
        "08_llm_engineering/extensions/operations_research_serving.md": (
            "../04_evaluation_benchmark.md",
        ),
    }
    for relative, targets in routes.items():
        text = (DOCS / relative).read_text(encoding="utf-8")
        links = {target for _, line in prose_lines(text) for target in LINK_PATTERN.findall(line)}
        for target in targets:
            assert target in links, (relative, target)


def test_quickstart_commands_have_make_targets():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    targets = set(re.findall(r"^([a-zA-Z0-9_-]+):", makefile, re.MULTILINE))

    for command in re.findall(r"\bmake ([a-zA-Z0-9_-]+)", readme):
        assert command in targets, command


def test_introduction_links_to_current_local_run_section():
    introduction = (DOCS / "00_introduction/README.md").read_text(encoding="utf-8")
    usage = (DOCS / "00_introduction/03_how_to_use_this_tutorial.md").read_text(
        encoding="utf-8"
    )

    for content in (introduction, usage):
        assert "../../README.md#本地运行" in content


def test_usage_guide_links_to_the_notebook_inventory():
    usage = (DOCS / "00_introduction/03_how_to_use_this_tutorial.md").read_text(
        encoding="utf-8"
    )
    assert "](../../notebooks/README.md)" in usage
    assert "](../appendix/B_environment_setup.md#colab-notebook-setup)" in usage


def test_chapter_eight_make_target_runs_all_documented_scripts():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    target_body = makefile.split("run-exp-ch08:\n", 1)[1].split("\n\n", 1)[0]
    expected = {
        "quantization_demo.py",
        "inference_benchmark.py",
        "cost_calculator.py",
        "llm_engineering_demo.py",
    }

    assert expected == set(re.findall(r"ch08_llm_engineering/([^\s]+\.py)", target_body))


def test_chapter_five_offline_make_scripts_are_documented():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    recipe = re.search(r"(?m)^run-exp-ch05:[^\n]*\n((?:\t[^\n]+\n)+)", makefile)
    assert recipe
    scripts = set(re.findall(r"\bcode/ch05_llm_basics/(\w+\.py)", recipe[1]))
    assert scripts and "llm_api_demo.py" not in scripts
    guide = (DOCS / "appendix/C_code_guide.md").read_text(encoding="utf-8")
    documented = set(re.findall(r"\b(\w+\.py)\b", guide))
    assert not scripts - documented, sorted(scripts - documented)


def appendix_command_blocks(name):
    text = (DOCS / "appendix" / name).read_text(encoding="utf-8")
    return re.findall(
        r"(?ms)^ {0,3}(`{3,}|~{3,})[ \t]*(python|bash|sh)[ \t]*\n(.*?)^ {0,3}\1[ \t]*$",
        text,
    )


def test_appendix_code_blocks_parse_without_running_commands():
    for name in (
        "B_environment_setup.md", "B_local_inference.md", "B_api_configuration.md",
    ):
        for _, language, block in appendix_command_blocks(name):
            if language == "python":
                if not any(line.lstrip().startswith(("!", "%")) for line in block.splitlines()):
                    ast.parse(block, filename=name)
            else:
                result = subprocess.run(["bash", "-n"], input=block, text=True, capture_output=True)
                assert result.returncode == 0, (name, result.stderr)


def test_api_examples_choose_a_provider_explicitly():
    sample_env = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert re.search(r"(?m)^LLM_PROVIDER\s*=\s*local(?:[ \t]*(?:#.*)?)$", sample_env)
    for name in ("B_api_configuration.md", "B_local_inference.md"):
        providers = []
        for _, language, block in appendix_command_blocks(name):
            if language == "python":
                continue
            for line in block.replace("\\\n", " ").splitlines():
                if not re.match(r"\s*python(?:3)?\s+code/ch05_llm_basics/llm_api_demo\.py\b", line):
                    continue
                args = shlex.split(line, comments=True)[2:]
                provider = re.search(r"(?:^| )--provider[= ](\S+)", " ".join(args))
                assert provider, (name, line)
                providers.append(provider[1])
        assert "local" in providers, name
        if name == "B_local_inference.md":
            assert set(providers) == {"local"}


def test_legacy_clip_setup_installs_optional_dependencies():
    guide = (DOCS / "appendix/C_code_guide.md").read_text(encoding="utf-8")
    commands = re.findall(r"\bpip install ([^`\n]+)", guide)
    clip_installs = [set(shlex.split(line)) for line in commands if "openai-clip" in line.split()]
    assert clip_installs and all({"openai-clip", "torch", "pillow", "seaborn"} <= packages
                                for packages in clip_installs)
