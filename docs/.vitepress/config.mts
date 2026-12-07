import { defineConfig } from 'vitepress'
import { writeFile } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const rootReadmePath = fileURLToPath(new URL('../../README.md', import.meta.url))

const chapterHomeSources = [
  '00_introduction', '01_dsp', '02_optimization', '03_deep_learning_fast',
  '04_transformer', '05_llm_basics', '06_llm_applications',
  '07_multimodal_llm', '08_llm_engineering', 'appendix',
]

const isEdgeOne = process.env.EDGEONE === '1'
const baseConfig = isEdgeOne ? '/' : '/signal-to-intelligence/'
const githubRepo = 'https://github.com/datawhalechina/signal-to-intelligence'
const githubCodeBase = `${githubRepo}/blob/main/code/`
const githubProjectsBase = `${githubRepo}/blob/main/projects/`
const notebookMap: Record<string, string> = {
  '01_dsp': 'ch01_dsp_interactive.ipynb',
  '02_optimization': 'ch02_optimization_interactive.ipynb',
  '03_deep_learning_fast': 'ch03_deep_learning_interactive.ipynb',
  '04_transformer': 'ch04_transformer_interactive.ipynb',
  '05_llm_basics': 'ch05_llm_interactive.ipynb',
  '06_llm_applications': 'ch06_llm_applications_interactive.ipynb',
  '07_multimodal_llm': 'ch07_multimodal_interactive.ipynb',
  '08_llm_engineering': 'ch08_engineering_interactive.ipynb',
}

export default defineConfig({
  lang: 'zh-CN',
  title: "从信号到智能：写给工程师的大模型教程",
  description: "以思想迁移串联信号表示、参数学习、语言生成与多模态实践",
  base: baseConfig,
  ignoreDeadLinks: true,
  rewrites: Object.fromEntries(chapterHomeSources.map(chapter => [
    `${chapter}/README.md`, `${chapter}/index.md`,
  ])),
  async buildEnd(siteConfig) {
    for (const chapter of chapterHomeSources) {
      await writeFile(join(siteConfig.outDir, chapter, 'README.html'),
        '<!doctype html><meta charset="utf-8"><title>章节首页</title>' +
        '<script>location.replace("./" + location.search + location.hash)</script>' +
        '<a href="./">进入章节首页</a>')
    }
    for (const oldPage of ['INDEX.html', 'legacy-navigation.html']) {
      await writeFile(join(siteConfig.outDir, 'appendix', oldPage),
        '<!doctype html><meta charset="utf-8"><title>附录旧入口</title>' +
        '<script>location.replace("./" + location.search + location.hash)</script>' +
        '<a href="./">进入附录首页</a>')
    }
    await writeFile(join(siteConfig.outDir, 'appendix', 'D_math_quick_reference.html'),
      '<!doctype html><meta charset="utf-8"><title>数学前置</title>' +
      '<script>location.replace("./A_math_reference.html" + location.search + ' +
      '(location.hash || "#各章需要哪些数学基础"))</script>' +
      '<a href="./A_math_reference.html#各章需要哪些数学基础">查看各章数学前置</a>')
    for (const [oldPage, section, label] of [
      ['B_cloud_deployment.html', 'colab-notebook-setup', '远程 Notebook'],
      ['B_docker_cnb.html', '容器运行', '容器运行'],
    ]) {
      await writeFile(join(siteConfig.outDir, 'appendix', oldPage),
        `<!doctype html><meta charset="utf-8"><title>${label}</title>` +
        `<script>location.replace("./B_environment_setup.html" + location.search + "#${section}")</script>` +
        `<a href="./B_environment_setup.html#${section}">查看${label}</a>`)
    }
    for (const [oldName, newName] of [
      ['01_why_llm_era', '01_overview'],
      ['03_overview', '01_overview'],
      ['05_how_to_use_this_tutorial', '03_how_to_use_this_tutorial'],
      ['02_learning_paths', '02_learning_plan'],
      ['task_learning_plan', '02_learning_plan'],
    ]) {
      await writeFile(join(siteConfig.outDir, '00_introduction', `${oldName}.html`),
        '<!doctype html><meta charset="utf-8"><title>导论旧入口</title>' +
        `<script>location.replace("./${newName}.html" + location.search + location.hash)</script>` +
        `<a href="./${newName}.html">阅读新版导论</a>`)
    }
    await writeFile(join(siteConfig.outDir, '00_introduction', '04_tools_and_infrastructure.html'),
      '<!doctype html><meta charset="utf-8"><title>实验运行条件</title>' +
      '<script>location.replace("./03_how_to_use_this_tutorial.html" + location.search + ' +
      '(location.hash || "#运行条件"))</script>' +
      '<a href="./03_how_to_use_this_tutorial.html#运行条件">查看实验运行条件</a>')
    await writeFile(join(siteConfig.outDir, '01_dsp', 'extensions', 'advanced_topics.html'),
      '<!doctype html><meta charset="utf-8"><title>窗函数与滤波器参数</title>' +
      '<script>location.replace("./window_and_filter_design.html" + location.search + location.hash)</script>' +
      '<a href="./window_and_filter_design.html">阅读窗函数与滤波器参数</a>')
    for (const [oldName, newName] of [
      ['02_qwen_vl', '03_multimodal_architecture'],
      ['03_high_resolution', '04_high_resolution'],
      ['04_applications', '05_applications'],
      ['05_case_studies', '06_case_studies'],
    ]) {
      await writeFile(join(siteConfig.outDir, '07_multimodal_llm', `${oldName}.html`),
        '<!doctype html><meta charset="utf-8"><title>第 7 章小节已更名</title>' +
        `<script>location.replace("./${newName}.html" + location.search + location.hash)</script>` +
        `<a href="./${newName}.html">阅读更新后的小节</a>`)
    }
  },
  markdown: {
    math: true,
    config(md) {
      // A standalone anchor works on GitHub. On the site, put the same ID
      // on its heading so old deep links, permalinks and the outline agree.
      md.core.ruler.before('inline', 'restore-heading-anchors', (state) => {
        const tokens = state.tokens
        for (let i = tokens.length - 1; i > 0; i--) {
          const heading = tokens[i]
          if (heading.type !== 'heading_open') continue
          let start = i - 1
          let anchor = tokens[start]
          if (anchor.type === 'paragraph_close' && tokens[i - 2]?.type === 'inline' &&
              tokens[i - 3]?.type === 'paragraph_open') {
            start = i - 3
            anchor = tokens[i - 2]
          } else if (anchor.type !== 'html_block') {
            continue
          }
          const match = /^<a id="([^"]+)" name="\1"><\/a>$/.exec(anchor.content.trim())
          if (!match) continue
          heading.attrSet('id', match[1])
          tokens.splice(start, i - start)
          i = start
        }
      })

      md.core.ruler.after('block', 'inject-notebook-block', (state) => {
        const pagePath = String((state.env as { path?: string } | undefined)?.path ?? '')
        if (!/\/docs\/0[1-8]_[^/]+\//.test(pagePath)) return
        if (/\/README\.md$/.test(pagePath)) return
        if (state.src.includes('## 在线 Notebook')) return

        const chapterMatch = pagePath.match(/\/docs\/(0[1-8]_[^/]+)\//)
        const chapter = chapterMatch?.[1]
        const notebookFile = chapter ? notebookMap[chapter] : undefined
        if (!notebookFile) return

        const notebookBlock = `
<section class="notebook-entry">
<p class="notebook-entry-title">本章交互 Notebook</p>
<p>在 <a href="https://colab.research.google.com/github/datawhalechina/signal-to-intelligence/blob/main/notebooks/${notebookFile}">Google Colab</a> 打开本章 Notebook。当前练习的运行方式见正文。</p>
</section>
`

        const Token = state.tokens[0]?.constructor
        if (!Token) return
        const token = new Token('html_block', '', 0)
        token.content = notebookBlock

        let insertIndex = 0
        const h1OpenIndex = state.tokens.findIndex(
          (item) => item.type === 'heading_open' && item.tag === 'h1'
        )

        if (h1OpenIndex >= 0) {
          const h1CloseIndex = state.tokens.findIndex(
            (item, index) => index > h1OpenIndex && item.type === 'heading_close' && item.tag === 'h1'
          )
          insertIndex = h1CloseIndex >= 0 ? h1CloseIndex + 1 : h1OpenIndex + 1

          while (
            state.tokens[insertIndex]?.type === 'paragraph_open' &&
            state.tokens[insertIndex + 1]?.type === 'inline' &&
            /^\*\*(核心问题|版本|最后更新)：/.test(state.tokens[insertIndex + 1].content.trim())
          ) {
            insertIndex += 3
          }
        }

        state.tokens.splice(insertIndex, 0, token)
      })

      md.core.ruler.after('inline', 'rewrite-code-links', (state) => {
        const sourcePath = String((state.env as { path?: string }).path ?? '')
        const chartDirectory = resolve(dirname(rootReadmePath), 'assets')
        const publicDirectory = resolve(dirname(rootReadmePath), 'docs/public')
        const walk = (tokens: any[]) => {
          for (const token of tokens) {
            if (token.type === 'image' || token.type === 'link_open') {
              const attribute = token.type === 'image' ? 'src' : 'href'
              const url = token.attrGet(attribute)
              const match = url?.match(/^((?:\.\.\/)+assets\/)([^?#]+)(.*)$/)
              const publicMatch = url?.match(/^((?:(?:\.\.\/)+|\.\/)?public\/)(.+)$/)
              if (sourcePath && match && resolve(dirname(sourcePath), match[1]) === chartDirectory) {
                // GitHub reads the tracked chart; the site serves its public mirror.
                token.attrSet(attribute, `/assets/${match[2]}${match[3]}`)
              } else if (sourcePath && publicMatch && resolve(dirname(sourcePath), publicMatch[1]) === publicDirectory) {
                token.attrSet(attribute, `/${publicMatch[2]}`)
              }
            }
            if (token.type === 'link_open') {
              const href = token.attrGet('href')
              if (href && /^(?:\.\.\/)+code\//.test(href)) {
                token.attrSet('href', href.replace(/^(?:\.\.\/)+code\//, githubCodeBase))
              } else if (href && /^(?:\.\.\/)+projects\//.test(href)) {
                token.attrSet('href', href.replace(/^(?:\.\.\/)+projects\//, githubProjectsBase))
              } else if (href && /^(?:\.\.\/)+(notebooks|deploy)\//.test(href)) {
                token.attrSet('href', href.replace(/^(?:\.\.\/)+/, `${githubRepo}/blob/main/`))
              } else if (href && href.startsWith('../')) {
                const pathPart = href.split(/[?#]/, 1)[0]
                if (sourcePath && resolve(dirname(sourcePath), pathPart) === rootReadmePath) {
                  token.attrSet('href', `${githubRepo}/blob/main/README.md${href.slice(pathPart.length)}`)
                }
              }
            }

            if (token.children && token.children.length > 0) {
              walk(token.children)
            }
          }
        }

        walk(state.tokens)
      })
    }
  },
  themeConfig: {
    nav: [
      { text: '代码库', link: 'https://github.com/datawhalechina/signal-to-intelligence' },
    ],
    search: {
      provider: 'local',
      options: {
        translations: {
          button: {
            buttonText: '搜索文档',
            buttonAriaLabel: '搜索文档'
          },
          modal: {
            noResultsText: '无法找到相关结果',
            resetButtonTitle: '清除查询条件',
            footer: {
              selectText: '选择',
              navigateText: '切换'
            }
          }
        }
      }
    },
    sidebar: [
      {
        text: '0. 介绍与学习路径',
        link: '/00_introduction/',
        items: [
          { text: '0.1 从信号处理到大模型与多模态', link: '/00_introduction/01_overview' },
          { text: '0.2 学习路径与练习', link: '/00_introduction/02_learning_plan' },
          { text: '0.3 如何使用本教程', link: '/00_introduction/03_how_to_use_this_tutorial' }
        ]
      },
      {
        text: '1. 数字信号处理基础',
        link: '/01_dsp/',
        items: [
          { text: '1.1 信号的三种视角', link: '/01_dsp/01_signals' },
          { text: '1.2 傅里叶变换与频谱分析', link: '/01_dsp/02_fourier' },
          { text: '1.3 滤波器与卷积', link: '/01_dsp/03_filters' },
          { text: '1.4 时频分析', link: '/01_dsp/04_time_freq' },
          { text: '1.5 随机信号', link: '/01_dsp/05_random_signals' },
          { text: '1.6 信号检测', link: '/01_dsp/06_signal_detection' },
          { text: '1.7 信号估计', link: '/01_dsp/07_signal_estimation' },
          { text: '1.8 矩阵分解', link: '/01_dsp/08_matrix_decomposition' },
          {
            text: '按需选读',
            items: [
              { text: '1.E1 窗函数与滤波器参数', link: '/01_dsp/extensions/window_and_filter_design' },
              { text: '1.E2 重采样与抗混叠', link: '/01_dsp/extensions/multirate_sampling' },
              { text: '1.E3 状态递推、稳定性与反馈', link: '/01_dsp/extensions/linear_systems' },
              { text: '1.E4 时间序列与递推估计', link: '/01_dsp/extensions/stochastic_processes' },
              { text: '1.E5 Fisher 信息与估计下界', link: '/01_dsp/extensions/estimation_bounds' },
              { text: '1.E6 子空间频率估计', link: '/01_dsp/extensions/subspace_frequency_estimation' }
            ]
          }
        ]
      },
      {
        text: '2. 优化算法与传统机器学习',
        link: '/02_optimization/',
        items: [
          { text: '2.1 梯度下降', link: '/02_optimization/01_gradient_descent' },
          { text: '2.2 动量与自适应优化器', link: '/02_optimization/02_adaptive_optimizers' },
          { text: '2.3 优化器与模型的分工', link: '/02_optimization/03_optimization_and_traditional_ml' },
          { text: '2.4 数值方法', link: '/02_optimization/04_numerical_methods' },
          { text: '2.5 线性与逻辑回归', link: '/02_optimization/05_linear_logistic_regression' },
          { text: '2.6 支持向量机与核方法', link: '/02_optimization/06_svm_kernel_methods' },
          { text: '2.7 决策树与随机森林', link: '/02_optimization/07_decision_trees_random_forest' },
          { text: '2.8 降维、聚类与异常检测', link: '/02_optimization/08_data_mining_patterns' },
          {
            text: '按需选读',
            items: [
              { text: '2.E1 凸性、最优条件与对偶', link: '/02_optimization/extensions/convex_analysis' },
              { text: '2.E2 二阶方法、学习率调度与正则化', link: '/02_optimization/extensions/advanced_optimization' },
              { text: '2.E3 把资源分配写成变量、目标与约束', link: '/02_optimization/extensions/operations_research_basics' },
              { text: '2.E4 沿树节点检查递归预测', link: '/02_optimization/extensions/tree_data_structures' }
            ]
          }
        ]
      },
      {
        text: '3. 深度学习快速通道',
        link: '/03_deep_learning_fast/',
        items: [
          {
            text: '表示与序列主线',
            items: [
              { text: '3.1 为什么需要深度学习', link: '/03_deep_learning_fast/01_why_deep_learning' },
              { text: '3.2 CNN：局部计算、权重共享与可学习核', link: '/03_deep_learning_fast/02_cnn_essence' },
              { text: '3.5 序列建模与一维信号处理', link: '/03_deep_learning_fast/05_sequence_models_and_1d_signals' },
              { text: '3.6 Transformer 的长依赖路径与规模化条件', link: '/03_deep_learning_fast/06_why_transformer_better' }
            ]
          },
          {
            text: '视觉任务分支',
            items: [
              { text: '3.3 从分类到检测', link: '/03_deep_learning_fast/03_yolo_detection' },
              { text: '3.4 从框到掩码：提示驱动分割', link: '/03_deep_learning_fast/04_image_segmentation' }
            ]
          },
          {
            text: '按需选读',
            items: [
              { text: '3.E1 深度学习理论', link: '/03_deep_learning_fast/extensions/deep_learning_theory' },
              { text: '3.E2 深度、位姿与多视图重建', link: '/03_deep_learning_fast/extensions/vision_geometry_and_3d' }
            ]
          }
        ]
      },
      {
        text: '4. Transformer 架构',
        link: '/04_transformer/',
        items: [
          { text: '4.1 自注意力机制', link: '/04_transformer/01_attention' },
          { text: '4.2 多头注意力', link: '/04_transformer/02_multihead' },
          { text: '4.3 位置编码', link: '/04_transformer/03_positional_encoding' },
          { text: '4.4 完整架构', link: '/04_transformer/04_architecture' },
          {
            text: '按需选读',
            items: [
              { text: '4.E1 投影与注意力分数', link: '/04_transformer/extensions/vector_space_basics' },
              { text: '4.E2 连接图与消息传递', link: '/04_transformer/extensions/graph_theory_basics' },
              { text: '4.E3 注意力变体', link: '/04_transformer/extensions/attention_variants' }
            ]
          }
        ]
      },
      {
        text: '5. 大语言模型基础',
        link: '/05_llm_basics/',
        items: [
          { text: '5.1 预训练', link: '/05_llm_basics/01_pretraining' },
          { text: '5.2 训练数据', link: '/05_llm_basics/02_training_data' },
          { text: '5.3 模型家族与选型', link: '/05_llm_basics/03_model_families' },
          { text: '5.4 微调与 LoRA', link: '/05_llm_basics/04_finetuning' },
          { text: '5.5 后训练与奖励反馈', link: '/05_llm_basics/05_rl_alignment' },
          { text: '5.6 模型评估', link: '/05_llm_basics/06_evaluation' },
          {
            text: '按需选读',
            items: [
              { text: '5.E1 预测、压缩与配对概率', link: '/05_llm_basics/extensions/information_theory_basics' },
              { text: '5.E2 LLM 训练过程', link: '/05_llm_basics/extensions/llm_training_details' },
              { text: '5.E3 PPO、DPO 与 GRPO 目标', link: '/05_llm_basics/extensions/alignment_details' },
              { text: '5.E4 多步交互与策略训练', link: '/05_llm_basics/extensions/agentic_rl' },
              { text: '5.E5 参数高效微调方法', link: '/05_llm_basics/extensions/finetuning_survey' },
              { text: '5.E6 评估样本与评分复核', link: '/05_llm_basics/extensions/evaluation_survey' },
              { text: '5.E7 生成与缓存复用', link: '/05_llm_basics/extensions/inference_optimization' },
              { text: '5.E8 词表构造与采样', link: '/05_llm_basics/extensions/tokenization_and_sampling' }
            ]
          }
        ]
      },
      {
        text: '6. 大语言模型应用',
        link: '/06_llm_applications/',
        items: [
          { text: '6.1 Prompt 工程', link: '/06_llm_applications/01_prompt_engineering' },
          { text: '6.2 微调', link: '/06_llm_applications/02_finetuning' },
          { text: '6.3 RAG', link: '/06_llm_applications/03_rag' },
          { text: '6.4 Agent', link: '/06_llm_applications/04_agent' },
          { text: '6.5 应用流程设计', link: '/06_llm_applications/05_system_design' },
          {
            text: '按需选读',
            items: [
              { text: '6.E1 微调数据、更新与保存', link: '/06_llm_applications/extensions/finetuning_advanced' },
              { text: '6.E2 RAG 诊断与优化', link: '/06_llm_applications/extensions/rag_advanced' },
              { text: '6.E3 工具校验、权限与故障处理', link: '/06_llm_applications/extensions/agent_advanced' },
              { text: '6.E4 提示搜索与额外调用', link: '/06_llm_applications/extensions/prompt_search' }
            ]
          }
        ]
      },
      {
        text: '7. 多模态大语言模型',
        link: '/07_multimodal_llm/',
        items: [
          { text: '7.1 视觉—语言对齐', link: '/07_multimodal_llm/01_vision_language' },
          { text: '7.2 从非视觉信号到语言对齐', link: '/07_multimodal_llm/02_signal_language_alignment' },
          { text: '7.3 编码器、接口与融合', link: '/07_multimodal_llm/03_multimodal_architecture' },
          { text: '7.4 高分辨率图像处理', link: '/07_multimodal_llm/04_high_resolution' },
          { text: '7.5 应用与指标', link: '/07_multimodal_llm/05_applications' },
          { text: '7.6 预测与错误对照', link: '/07_multimodal_llm/06_case_studies' },
          {
            text: '按需选读',
            items: [
              { text: '7.E1 配对数据与参数更新', link: '/07_multimodal_llm/extensions/multimodal_training_details' },
              { text: '7.E2 区域、文本与来源交接', link: '/07_multimodal_llm/extensions/multimodal_applications_advanced' }
            ]
          }
        ]
      },
      {
        text: '8. LLM 工程实践与部署',
        link: '/08_llm_engineering/',
        items: [
          { text: '8.1 基线、指标与测量', link: '/08_llm_engineering/04_evaluation_benchmark' },
          { text: '8.2 推理优化', link: '/08_llm_engineering/02_inference_optimization' },
          { text: '8.3 模型压缩：量化、剪枝与蒸馏', link: '/08_llm_engineering/01_quantization_distillation' },
          { text: '8.4 成本优化', link: '/08_llm_engineering/03_cost_optimization' },
          { text: '8.5 生产系统设计', link: '/08_llm_engineering/05_production_system' },
          { text: '8.6 多模态输入预算与设备验收', link: '/08_llm_engineering/06_edge_multimodal_deployment' },
          {
            text: '按需选读',
            items: [
              { text: '8.E1 部署对照实验', link: '/08_llm_engineering/extensions/inference_deployment' },
              { text: '8.E2 调度、路由与容量验证', link: '/08_llm_engineering/extensions/operations_research_serving' },
              { text: '8.E3 推理加速与硬件适配', link: '/08_llm_engineering/extensions/hardware_acceleration_and_conversion' }
            ]
          }
        ]
      },
      {
        text: '附录',
        link: '/appendix/',
        items: [
          {
            text: '查知识',
            collapsed: false,
            items: [
              { text: '数学与符号参考', link: '/appendix/A_math_reference' },
              { text: '术语表', link: '/appendix/G_glossary' }
            ]
          },
          {
            text: '跑实验',
            collapsed: true,
            items: [
              { text: '环境与运行方式', link: '/appendix/B_environment_setup' },
              { text: '实验索引', link: '/appendix/C_code_guide' }
            ]
          },
          {
            text: '接模型和数据',
            collapsed: true,
            items: [
              { text: 'API 配置', link: '/appendix/B_api_configuration' },
              { text: '本地推理', link: '/appendix/B_local_inference' },
              { text: '模型与数据获取', link: '/appendix/B_model_sources' }
            ]
          },
          {
            text: '参与贡献',
            link: '/appendix/E_project_maintenance'
          }
        ]
      }
    ],

    socialLinks: [
      { icon: 'github', link: 'https://github.com/datawhalechina/signal-to-intelligence' }
    ],

    editLink: {
      pattern: 'https://github.com/datawhalechina/signal-to-intelligence/blob/main/docs/:path'
    },

    footer: {
      message: '本教程采用 CC BY-NC-SA 4.0 许可协议',
      copyright: 'Copyright © 2024-2026'
    }
  }
})
