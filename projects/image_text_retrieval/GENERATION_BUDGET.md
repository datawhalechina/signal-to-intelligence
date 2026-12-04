# 三档视觉预算：固定规则与实际记录

## 运行前固定什么

延续单图接口，不增加模型或训练参数。固定Qwen2.5-VL-3B版本、CUDA BF16、SDPA、slow处理器、提示、贪心解码和32个新增token上限。按冻结COCO清单取前10张，与既有BLIP观察样本对应，但不继承BLIP质量判断。图片不用于选提示或采用配置。

预先固定名义64、256、1024三档，每档设置 `min_pixels=max_pixels=预算*28*28`，实际位置数逐图读取。低→中→高依次在独立新进程运行；不得同时运行测试、构建或其他模型任务。每档逐图先执行一次带hook的接口诊断，核对视觉输出与语言输入一致，移除hook后再预热2次，再对10图按固定顺序生成3轮，共30次计时。诊断和预热不进入延迟统计。

计时包含预处理后输入已在GPU上的完整 `generate()` 与前后CUDA同步，不包含图片读取、预处理、主机传输、模型加载或文本解码。记录每次新增token数、原始token ID和文本；不同长度的调用不视为等长算子速度对照。不测TTFT或逐token延迟。

记录加载后、预热后及计时后CPU RSS／VmHWM与PyTorch显存。计时前重置CUDA峰值；CPU峰值仍包含加载历史。hook保存的副本在计时前释放，但分配器保留块可能仍在，因此报告缓存范围，不将保留显存全部归因于当前输入。只有一组固定顺序运行，后台负载、温度和频率未隔离，不外推生产长尾或通用加速比。

输出稳定性逐图检查三轮文本和token ID；不稳定也完整报告，不挑选较好的输出。每档保存诊断与计时输出，两者分开。本次无人工事实成绩、预设采用门槛或预算选优，状态保持待复核。模型错误/OOM中止本档，不降精度或跳过失败图片。

## 缓存完整后怎样运行

默认只读取已保存摘要，不加载模型或下载文件：

```bash
python -m projects.image_text_retrieval.generation_budget
```

三档分别启动新进程，`--budget`依次为64、256、1024，输出目录分别使用新目录：

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  /home/yulinlin/anaconda3/envs/llm_vllm_cu128/bin/python \
  -m projects.image_text_retrieval.generation_budget --run-model --budget 64 \
  --snapshot data/external/model-cache/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3 \
  --output-dir projects/image_text_retrieval/outputs/generation_budget_64_01
```

运行前已建立本页规则；结果完成后追加实测记录，尚未运行不填示意成绩。
