# 附录 E：项目维护说明

发现概念、公式、代码或运行问题，欢迎提 [Issue](https://github.com/datawhalechina/signal-to-intelligence/issues)。请附页面或脚本、复现输入，以及预期与实际结果。Datawhale 提供协作和发布支持，项目负责人为 `lynn_jingjing`。

## 编辑正文、章首页和选读

- **章首页**先讲本章在解决什么问题，再给小节目录和按需选读。运行步骤放在对应实验页。
- **正文小节**在「核心问题」后交代具体输入、要做的判断和为什么。二、三级标题直接写对象或运算，例如「Q/K 点积怎样变成聚合权重」。
- **实验**写清改变什么、固定什么、如何运行及从哪项结果作判断。合成数据、模型回放和设备实测分别标明；只在首次涉及该限制的位置说明。
- **选读**用「选读：具体问题」作标题，收独立推导、变体和诊断。跳过选读也应能接着读正文、做正文练习。

教学习惯与信号处理做对照时，指出哪些量、运算或假设对应；首次引入公式时，在本页定义变量、维度与成立条件。改标题或文件路径时，同步入口并保留已发布的锚点。

### 术语表维护规则

为跨章使用或容易混淆的词给出简短定义，链接主要讲解处，必要时加一组易混概念对照。公式集中在[数学与符号参考](A_math_reference.md)。

## 单一源头原则

| 内容 | 修改位置 |
|---|---|
| 章节正文与图解 | `docs/`；章节首页用 `README.md`，站点首页用 `docs/index.md` |
| 章节实验实现 | `code/`；Notebook 和测试复用已有实现 |
| 项目配置、运行命令与完整结果 | 对应 `projects/` 目录；正文引用代表性结果 |
| Python 依赖、运行目标 | `pyproject.toml`、`Makefile` |
| 文档站命令、CI 与发布规则 | `package.json`、`.github/workflows/` |
| 模型和数据集登记 | `configs/models.yaml`、`configs/datasets.yaml` |

## 图片资产同步

生成图维护在 `assets/`，构建时同步到 `docs/public/assets/`，不手动编辑镜像。章节 SVG 维护在 `docs/public/diagrams/`。新增或替换图片时填替代文本，并检查站点窄屏。仅需同步时运行 `make sync-assets`。

## Notebook 维护规则

Notebook 保留调参、交互与绘图，通过 `notebooks.bootstrap.load_code_module` 复用 `code/`。修改后从头执行并检查输出；执行结果另存，不覆盖提交的源文件。例如：

```bash
python -m nbconvert --execute --to notebook \
  --ExecutePreprocessor.timeout=180 \
  --output-dir=/tmp/tutorial-notebooks notebooks/ch08_engineering_interactive.ipynb
```

## 模型与数据集维护规则

登记名称、用途、访问方式、固定版本、许可和运行条件。默认实验与测试使用小型夹具或本地生成数据；联网、API 和真实模型推理通过明确的可选命令启动。

### 提交规则

- 不提交密钥、私有下载地址、大型数据或模型权重；凭据从进程环境读取。
- 可提交的小型数据夹具注明来源和许可。项目运行产物留在各自 `outputs/`；正式结果记录输入、版本和运行条件。
- 缓存、虚拟环境、站点构建产物和临时审稿记录留在本地。

## 测试维护规则

| 改了什么 | 本地命令 |
|---|---|
| 核心算法和数值行为 | `make test-core` |
| 教程算例 | `make test-examples` |
| 项目流程、数据检查或指标 | `make test-projects` |
| 文档链接、图片、命令或 Notebook 语法 | `make test-docs` |

### Makefile 使用

`make help` 列出可用目标；运行实验见[实验索引](C_code_guide.md)。新增命令若会下载、启动服务或清除文件，在帮助中注明。

## 发布前检查

```bash
make test
npm run docs:build
python scripts/check_site_links.py docs/.vitepress/dist --base /signal-to-intelligence/
```

根路径版本用 `EDGEONE=1 npm run docs:build`，链接检查改用 `--base /`。本地编辑站点可用 `npm run docs:dev`；预览已构建页面用 `npm run docs:preview`。

## GitHub Pages 发布

PR 检查运行 CPU 测试、构建站点并检查链接，不部署。主分支发布的触发条件见仓库的 `.github/workflows/deploy-docs.yml`。

<span id="建设记录入口"></span>
<span id="多模态增强与遗留任务拆分"></span>

## 项目结果与验证范围

从[项目索引](../../projects/README.md#按任务选择项目)查各项目实测报告、运行条件与未测范围。
