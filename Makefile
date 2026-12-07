.PHONY: help install install-ml install-llm install-rag install-hf install-vision install-all \
        test test-core test-examples test-projects test-docs test-cov lint lint-ch04 lint-project-signal-detection lint-project-vision-detection \
        lint-project-spatial-perception lint-project-image-text-retrieval \
        lint-project-audio-event-detection format \
        run-jupyter run-exp-ch01 run-exp-ch02 run-exp-ch03 run-exp-ch04 \
        run-exp-ch05 run-exp-ch05-api run-exp-ch06 run-project-prompt-comparison \
        run-exp-ch07 run-exp-ch07-heavy run-exp-ch08 run-project-signal-detection \
        run-project-signal-detection-cnn run-project-vision-detection \
        run-project-spatial-perception run-project-image-text-retrieval \
        run-project-audio-event-detection run-project-audio-robustness \
        run-project-alignment-training run-project-retrieval-comparison \
        prepare-project-image-text-data run-project-image-text-real \
        run-project-audio-compression validate-project-audio-data \
        run-project-audio-real-baseline prepare-project-audio-data run-all-exp \
        docker-check docker-up docker-up-gpu docker-down docker-logs docker-logs-gpu \
        clean clean-cache

help:
	@echo ""
	@echo "Signals to Intelligence"
	@echo "======================="
	@echo ""
	@echo "环境安装："
	@echo "  make install          安装核心依赖（第1-5章离线实验，CPU）"
	@echo "  make install-ml       安装深度学习依赖（第3-4章，需要 torch）"
	@echo "  make install-llm      安装 LLM API 依赖（第5-6章，需要 API Key）"
	@echo "  make install-rag      安装 RAG 依赖（第6章，langchain/faiss）"
	@echo "  make install-hf       安装 Hugging Face 生态（本地开源模型）"
	@echo "  make install-vision   安装 YOLO/DETR 视觉检测项目依赖"
	@echo "  make install-all      安装全部依赖"
	@echo ""
	@echo "代码实验（离线，无需 API Key / GPU）："
	@echo "  make run-exp-ch01     第1章：FFT、位置编码（主力 2 个）"
	@echo "  make run-exp-ch02     第2章：训练流程、LMS vs Adam、MMSE（主力 3 个）"
	@echo "  make run-exp-ch03     第3章：MLP、CNN、RNN（主力 3 个）"
	@echo "  make run-exp-ch04     第4章：自注意力（主力 1 个）"
	@echo "  make run-exp-ch05     第5章：离线示例（10 个）"
	@echo "  make run-exp-ch06     第6章：Prompt、微调、RAG、Agent 与系统选型（5 个）"
	@echo "  make run-exp-ch07     第7章：ViT、CLIP、高分辨率与评测图（8 个）"
	@echo "  make run-exp-ch08     第8章：压缩、推理、成本与工程配置模拟（4 个）"
	@echo "  make run-project-signal-detection  项目：信号检测方法对照与失败案例"
	@echo "  make run-project-vision-detection  项目：YOLO/DETR 对比（需 ANNOTATIONS、IMAGES_DIR）"
	@echo "  make run-project-spatial-perception  项目：位姿、三角化与深度敏感性"
	@echo "  make run-project-image-text-retrieval  项目：离线图文双向检索评价"
	@echo "  make prepare-project-image-text-data  校验本地 COCO 描述与图片，冻结清单"
	@echo "  make run-project-image-text-real  固定 CLIP + COCO 检索（默认仅用模型缓存）"
	@echo "  make run-project-audio-event-detection  项目：音频事件表示与文本对齐"
	@echo "  make run-project-audio-robustness  音频扩展：噪声与频率失配对照"
	@echo "  make run-project-audio-compression  音频扩展：时间分箱与表示开销"
	@echo "  make validate-project-audio-data  校验本地 ESC-10（需 ESC_ROOT、ESC_REVISION）"
	@echo "  make run-project-audio-real-baseline  类别原型基线（需 ESC_ROOT、ESC_MANIFEST）"
	@echo "  make run-all-exp      运行所有离线实验"
	@echo ""
	@echo "代码实验与数据准备（需要网络 / API Key / GPU / 额外依赖）："
	@echo "  make run-exp-ch05-api       第5章：LLM API 演示（先核对 LLM_PROVIDER 与凭据）"
	@echo "  make run-exp-ch07-heavy     第7章：旧版 CLIP 演示（需额外依赖与权重，支持 CPU 或 CUDA）"
	@echo "  make run-project-signal-detection-cnn  项目扩展：轻量 1D CNN（需 torch）"
	@echo "  make prepare-project-audio-data  联网准备固定版本 ESC-10 四类录音（约71 MB）"
	@echo ""
	@echo "测试："
	@echo "  make test             运行所有测试"
	@echo "  make test-core        只运行核心算法测试"
	@echo "  make test-examples    只运行教程算例测试"
	@echo "  make test-projects    只运行已归组的项目测试"
	@echo "  make test-docs        检查文档链接、图片、命令和 Notebook 语法"
	@echo "  make test-cov         运行测试并生成覆盖率报告"
	@echo "  make lint-ch04        第4章试点代码与测试的静态检查"
	@echo "  make lint-project-signal-detection  信号检测项目的静态检查"
	@echo "  make lint-project-vision-detection  视觉检测项目评估层的静态检查"
	@echo "  make lint-project-spatial-perception  空间感知项目静态检查"
	@echo "  make lint-project-image-text-retrieval  图文检索项目静态检查"
	@echo "  make lint-project-audio-event-detection  音频事件项目静态检查"
	@echo ""
	@echo "Docker（配置文件在 deploy/ 目录）："
	@echo "  make docker-check     离线解析 CPU/GPU 配置，不启动服务"
	@echo "  make docker-up        构建并启动 CPU 版 Jupyter（核心轻量实验）"
	@echo "  make docker-up-gpu    按需构建 GPU 版 Jupyter（先核对镜像与设备）"
	@echo "  make docker-down      停止容器"
	@echo "  make docker-logs      查看容器日志"
	@echo "  make docker-logs-gpu  查看 GPU 容器日志（含登录 token，勿公开）"
	@echo ""
	@echo "清理："
	@echo "  make clean            删除构建产物"
	@echo "  make clean-cache      删除缓存文件"
	@echo ""

# ── 环境安装 ──────────────────────────────────────────────

install:
	pip install -e .

install-ml:
	pip install -e ".[ml]"

install-llm:
	pip install -e ".[llm]"

install-rag:
	pip install -e ".[rag]"

install-hf:
	pip install -e ".[hf]"

install-vision:
	pip install -e ".[vision]"

install-all:
	pip install -e ".[all]"

# ── 代码实验 ──────────────────────────────────────────────

run-exp-ch01:
	python code/ch01_dsp/fft_spectrum.py
	python code/ch01_dsp/positional_encoding.py

run-exp-ch02:
	python code/ch02_optimization/linear_logistic_regression.py --workflow
	python code/ch02_optimization/lms_vs_adam.py
	python code/ch02_optimization/mmse_vs_nn.py

run-exp-ch03:
	python code/ch03_deep_learning_fast/polynomial_vs_mlp.py
	python code/ch03_deep_learning_fast/mnist_cnn.py
	python code/ch03_deep_learning_fast/rnn_structure.py

run-exp-ch04:
	python code/ch04_transformer/self_attention.py

# 第5章：默认离线示例（不需要 API Key，不需要 GPU）
run-exp-ch05:
	python code/ch05_llm_basics/tiny_attention_lm.py
	python code/ch05_llm_basics/bpe_tokenization.py
	python code/ch05_llm_basics/scaling_laws.py
	python code/ch05_llm_basics/autoregressive_generation.py
	python code/ch05_llm_basics/training_data_composition.py
	python code/ch05_llm_basics/model_families_evolution.py
	python code/ch05_llm_basics/lora_visualization.py
	python code/ch05_llm_basics/rlhf_pipeline.py
	python code/ch05_llm_basics/grpo_math.py
	python code/ch05_llm_basics/benchmark_comparison.py

# 第5章：API 演示（读取 LLM_PROVIDER，未设置时默认 local）
run-exp-ch05-api:
	python code/ch05_llm_basics/llm_api_demo.py

run-exp-ch06:
	python code/ch06_llm_applications/prompt_demo.py
	python code/ch06_llm_applications/finetuning_demo.py
	python code/ch06_llm_applications/rag_demo.py
	python code/ch06_llm_applications/agent_demo.py
	python code/ch06_llm_applications/system_design_demo.py

# 第 6 章最低实践：复算保存结果、运行只读流程，不加载模型。
run-project-prompt-comparison:
	python -m projects.prompt_comparison.main
	python -m projects.prompt_comparison.tool_workflow
	python -m projects.prompt_comparison.plot

run-exp-ch07:
	python code/ch07_multimodal_llm/vit_patches.py
	python code/ch07_multimodal_llm/clip_similarity.py
	python code/ch07_multimodal_llm/high_resolution_processing.py
	python code/ch07_multimodal_llm/qwen_vl_analysis.py
	python code/ch07_multimodal_llm/architecture_diagrams.py
	python code/ch07_multimodal_llm/explainer_diagrams.py
	python code/ch07_multimodal_llm/multimodal_applications.py
	python code/ch07_multimodal_llm/case_studies.py

# 第7章：旧版 CLIP 演示（torch、Pillow、seaborn、openai-clip 和 CLIP 权重）
# 脚本有 CUDA 时优先使用，否则使用 CPU。
run-exp-ch07-heavy:
	python code/ch07_multimodal_llm/clip_alignment_demo.py

# 第8章
run-exp-ch08:
	python code/ch08_llm_engineering/quantization_demo.py
	python code/ch08_llm_engineering/inference_benchmark.py
	python code/ch08_llm_engineering/cost_calculator.py
	python code/ch08_llm_engineering/llm_engineering_demo.py

run-project-signal-detection:
	python projects/signal_detection/main.py

run-project-signal-detection-cnn:
	python projects/signal_detection/cnn_main.py

run-project-vision-detection:
	python -m projects.vision_detection_comparison.main \
		--annotations "$(ANNOTATIONS)" --images-dir "$(IMAGES_DIR)" \
		--device "$(or $(DEVICE),cpu)" --limit "$(or $(LIMIT),50)"

run-project-spatial-perception:
	python -m projects.spatial_perception.main

run-project-image-text-retrieval:
	python -m projects.image_text_retrieval.main

prepare-project-image-text-data:
	@test -n "$(COCO_CAPTIONS)" -a -n "$(COCO_IMAGES)" -a -n "$(COCO_MANIFEST)" || \
		(echo "Set COCO_CAPTIONS, COCO_IMAGES and COCO_MANIFEST; downloads use the documented explicit CLI."; exit 1)
	python -m projects.image_text_retrieval.prepare_coco \
		--annotations "$(COCO_CAPTIONS)" --images-dir "$(COCO_IMAGES)" --manifest "$(COCO_MANIFEST)"

run-project-image-text-real:
	@test -n "$(COCO_IMAGES)" -a -n "$(COCO_MANIFEST)" -a -n "$(COCO_OUTPUT)" || \
		(echo "Set COCO_IMAGES, COCO_MANIFEST and a new COCO_OUTPUT directory."; exit 1)
	python -m projects.image_text_retrieval.real_retrieval \
		--images-dir "$(COCO_IMAGES)" --manifest "$(COCO_MANIFEST)" --output-dir "$(COCO_OUTPUT)"

run-project-alignment-training:
	python -m projects.image_text_retrieval.alignment_training

run-project-retrieval-comparison:
	python -m projects.image_text_retrieval.system_comparison

run-project-audio-event-detection:
	python -m projects.audio_event_detection.main

run-project-audio-robustness:
	python -m projects.audio_event_detection.robustness

run-project-audio-compression:
	python -m projects.audio_event_detection.compression

validate-project-audio-data:
	$(if $(strip $(ESC_ROOT)),,$(error Set ESC_ROOT to the local ESC-50 directory))
	$(if $(strip $(ESC_REVISION)),,$(error Set ESC_REVISION to the full upstream commit ID))
	python -m projects.audio_event_detection.esc10 \
		--dataset-root "$(ESC_ROOT)" --upstream-revision "$(ESC_REVISION)"

# 显式联网入口；不包含在 run-all-exp 或默认测试中。
prepare-project-audio-data:
	python -u -m projects.audio_event_detection.prepare_data \
		--dataset-root "$(or $(ESC_ROOT),data/external/esc10-four-class)"

run-project-audio-real-baseline:
	$(if $(strip $(ESC_ROOT)),,$(error Set ESC_ROOT to the local ESC-50 directory))
	$(if $(strip $(ESC_MANIFEST)),,$(error Set ESC_MANIFEST to the frozen manifest path))
	python -m projects.audio_event_detection.real_baseline \
		--dataset-root "$(ESC_ROOT)" --manifest "$(ESC_MANIFEST)"

# 运行所有离线实验（不需要 API Key，不需要 GPU）
run-all-exp:
	@echo "运行所有离线实验..."
	$(MAKE) run-exp-ch01
	$(MAKE) run-exp-ch02
	$(MAKE) run-exp-ch03
	$(MAKE) run-exp-ch04
	$(MAKE) run-exp-ch05
	$(MAKE) run-exp-ch06
	$(MAKE) run-exp-ch07
	$(MAKE) run-exp-ch08
	@echo "完成。图表已保存到 assets/ 目录。"

run-jupyter:
	jupyter lab --ip=0.0.0.0 --port=8888 --no-browser

# ── 测试 ──────────────────────────────────────────────────

.PHONY: sync-assets

sync-assets:
	python scripts/sync_assets.py

test: sync-assets
	env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/ -q

test-core:
	env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/core/ -q

test-examples:
	env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/examples/ -q

test-projects:
	env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/projects/ -q

test-docs: sync-assets
	env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/docs/ -q

test-cov: sync-assets
	env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p pytest_cov tests/ -q --cov=code --cov-report=html --cov-report=term-missing

lint:
	flake8 code tests --max-line-length=100
	mypy code --ignore-missing-imports

# 第4章采用核心计算与演示入口分层，作为渐进式质量门禁试点。
lint-ch04:
	flake8 code/ch04_transformer tests/core/test_ch04_transformer.py \
		tests/examples/test_transformer_demos.py --max-line-length=100

lint-project-signal-detection:
	flake8 projects/signal_detection tests/projects/test_signal_detection_project.py \
		tests/projects/test_signal_detection_cnn.py --max-line-length=100

lint-project-vision-detection:
	flake8 projects/vision_detection_comparison tests/projects/test_vision_detection_project.py \
		--max-line-length=100

lint-project-spatial-perception:
	flake8 projects/spatial_perception tests/projects/test_spatial_perception_project.py \
		--max-line-length=100

lint-project-image-text-retrieval:
	flake8 projects/image_text_retrieval tests/projects/test_image_text_retrieval_project.py \
		tests/projects/test_coco_retrieval.py \
		--max-line-length=100

lint-project-audio-event-detection:
	flake8 projects/retrieval_metrics.py projects/audio_event_detection \
		tests/projects/test_audio_event_detection_project.py tests/projects/test_esc10_adapter.py \
		tests/projects/test_real_audio_baseline.py \
		tests/projects/test_audio_data_preparation.py \
		--max-line-length=100

format:
	black code tests
	isort code tests

# ── Docker（配置文件在 deploy/）────────────────────────────

docker-check:
	docker compose -f deploy/docker-compose.yml config --quiet
	docker compose -f deploy/docker-compose.gpu.yml config --quiet

docker-up:
	docker compose -f deploy/docker-compose.yml up -d --build
	@echo "查看本地登录链接和 token：make docker-logs（日志不要公开分享）"

docker-up-gpu:
	docker compose -f deploy/docker-compose.gpu.yml up -d --build
	@echo "查看本地 GPU 登录 token：make docker-logs-gpu（默认宿主端口 8889）"

docker-down:
	docker compose -f deploy/docker-compose.yml down
	docker compose -f deploy/docker-compose.gpu.yml down

docker-logs:
	docker compose -f deploy/docker-compose.yml logs -f jupyter

docker-logs-gpu:
	docker compose -f deploy/docker-compose.gpu.yml logs -f jupyter-gpu

# ── 清理 ──────────────────────────────────────────────────

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf build/ dist/

clean-cache:
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf htmlcov/
	rm -rf .coverage
