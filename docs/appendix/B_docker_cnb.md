# 容器运行与 Cloud Native Buildpacks

本页说明仓库容器配置的检查方式，以及镜像、挂载和运行隔离。这里的 CNB 是 [Cloud Native Buildpacks](https://buildpacks.io/docs/)，用于从源码构建容器镜像，不是云开发环境或 GPU 服务。

## 镜像、容器与虚拟机 {#docker-基础}

镜像封装应用与用户态依赖，容器是基于镜像运行的隔离进程。容器共享宿主内核，虚拟机有自己的内核；Docker Desktop 可借助 Linux 虚拟机运行 Linux 容器。参见 [Docker 概念说明](https://docs.docker.com/learn/content/what-is-a-container/)。

| 对象 | 要保存或检查什么 |
|---|---|
| 镜像 | 来源、标签/摘要、基础系统、依赖版本和架构 |
| 容器 | 启动命令、用户、资源限制、环境与退出状态 |
| 挂载 | 宿主与容器路径、读写权限、数据及缓存持久化 |
| 端口 | 监听地址、认证、可访问范围与冲突 |

## 本仓库容器运行

配置位于 [CPU Compose](../../deploy/docker-compose.yml) 与 [GPU Compose](../../deploy/docker-compose.gpu.yml)，共用 [Dockerfile](../../deploy/Dockerfile)。CPU 使用 Python 基础镜像，GPU 使用可配置的 PyTorch/CUDA 基础镜像；核心依赖、Jupyter 与中文字体在构建时安装，不在每次服务启动时重复安装。

### 启动前检查路径与认证

默认保留 Jupyter 随机 token 认证，以非 root 用户运行。宿主端口绑定 `127.0.0.1`，CPU/GPU 分别使用 8888/8889；容器内监听 `0.0.0.0` 供映射使用。仓库通过相对于 Compose 文件的 `..` 挂载到 `/workspace`，不将 `deploy/` 当作仓库根目录。

可在仓库根目录先检查 Compose 解析，不启动容器：

```bash
make docker-check
```

默认离线启动不要求 `.env` 或 API Key，Compose 不自动把凭据注入容器。启动、登录、权限与停止步骤以 [deploy 使用说明](../../deploy/README.md)为准。自定义 Compose 项目目录时要重新核对相对路径，规则见 [Compose 文档](https://docs.docker.com/reference/cli/docker/compose/)。登录日志含 token，不公开分享。

### 核对依赖、挂载与 GPU

| 检查 | 通过条件 |
|---|---|
| 仓库挂载 | 容器内可见 `pyproject.toml`、`code/`、`tests/`；输出回到预期宿主目录 |
| Python 依赖 | 核心依赖已构建入镜像；新增可选依赖时按项目锁定环境单独验证 |
| 模型缓存 | 与下载时使用相同的固定版本；挂载目录、用户和读写权限一致 |
| GPU | 宿主驱动、容器工具链与镜像兼容；在容器内另核对 PyTorch 可用性 |
| Notebook | 认证生效、端口范围受控、文件可保存和重新读取 |

GPU 镜像中的固定 CUDA/PyTorch 版本不能视为适配所有显卡。参考[本地推理](B_local_inference.md#gpu-加速-可选)检查当前设备与项目版本。

### 启动与验证

按 [deploy 说明](../../deploy/README.md)选择启动操作。修改宿主端口、挂载目录或 UID/GID 后先重新解析配置；GPU 镜像选择与宿主驱动仍需独立验证。

容器中先运行 `python code/ch01_dsp/fft_spectrum.py`，检查图表，再运行 `make test`。保留镜像摘要、挂载、Python 版本和测试结果。配置解析通过不表示镜像拉取、Jupyter 登录、GPU 或实验已经验证。

## 构建镜像时固定什么 {#dockerfile-详细讲解}

仓库 [Dockerfile](../../deploy/Dockerfile)明确基础镜像、工作目录、系统包、Python 依赖、运行用户和启动命令；根目录 `.dockerignore` 的构建白名单排除凭据、数据与权重。需要扩展时固定新依赖和实际镜像摘要，再复验任务与资源。模型文件按许可和体积决定缓存或挂载，不把私有数据与密钥复制进镜像。

构建缓存与多阶段构建用于减少重复安装和最终镜像内容，不能代替依赖版本与运行验证。Dockerfile 语法与构建方法见 [Docker 构建文档](https://docs.docker.com/build/)，教程不另展开通用 Docker 课程。

## Dockerfile 与 Buildpacks 怎样选择 {#docker-vs-cnb-对比}

Dockerfile 显式描述构建步骤，适合需要控制系统库、CUDA 或运行用户的场景。Buildpacks 根据源码与 builder 组织构建；仍需核对 builder、构建包、运行镜像、Python 版本与系统依赖。二者都生成镜像，镜像大小、速度和维护成本取决于具体配置，不按工具名称预判。

## Cloud Native Buildpacks {#cnb-cloud-native-buildpacks}

本仓库没有固定 builder 与验证过的 Buildpacks 配置。需要尝试时，按 [Buildpacks 官方入门](https://buildpacks.io/docs/)选择 builder、核对 Python 包安装与启动过程，保存构建日志和镜像摘要，再执行与 Dockerfile 镜像相同的输入、权限和质量检查。

## 远程环境与服务发布 {#云平台部署}

远程 Notebook、会话限制和文件传输见[云端指南](B_cloud_deployment.md)。容器化不自动提供公网服务安全：对外发布需另配置认证、网络访问、资源限制、日志和恢复，见[8.5 运行控制](../08_llm_engineering/05_production_system.md)。具体平台的镜像推送和服务创建按其官方文档执行，不在本教程维护多套厂商 CLI 流程。

## 常见问题与解决

| 现象 | 优先核对 |
|---|---|
| 容器看不到仓库或无法安装包 | Compose 项目目录、挂载路径、容器工作目录与权限 |
| 启动慢或反复下载 | 依赖是否每次启动安装、模型缓存是否挂载、网络和磁盘 |
| GPU 不可用 | 驱动、容器工具链、镜像架构和项目所需框架版本 |
| 端口冲突或无法登录 | 同时启动的服务、绑定地址、认证配置和访问方式 |
| 文件重启后丢失 | 写入的是容器可写层还是宿主持久化挂载 |

## 安全最佳实践

使用最小权限用户和受控挂载，不把宿主敏感目录或 Docker socket 暴露给学习容器。凭据按运行时注入，限制 Notebook 和模型端口的访问范围，镜像来源、更新和漏洞扫描按部署要求记录。停止、删除容器前先确认输出已保存在持久化目录。

## 相关链接

安装与实验入口见[环境配置](B_environment_setup.md)和[代码指南](C_code_guide.md)；图片、测试和发布规范见[项目维护说明](E_project_maintenance.md)。

<details>
<summary>旧标题定位入口</summary>

<span id="附录b-docker-与-cnb-容器化部署指南"></span>
<span id="快速导航"></span>
<span id="前置说明"></span>
<span id="核心区别"></span>
<span id="选择建议"></span>
<span id="docker-是什么"></span>
<span id="docker-核心概念"></span>
<span id="基础-dockerfile-结构"></span>
<span id="各指令详解"></span>
<span id="from-基础镜像"></span>
<span id="workdir-工作目录"></span>
<span id="copy-vs-add"></span>
<span id="run-执行命令"></span>
<span id="expose-暴露端口"></span>
<span id="cmd-vs-entrypoint"></span>
<span id="env-环境变量"></span>
<span id="llm-应用-docker-化实例"></span>
<span id="示例1-ollama-服务容器化"></span>
<span id="示例2-python-llm-应用"></span>
<span id="docker-最佳实践"></span>
<span id="_1-多阶段构建-减小镜像大小"></span>
<span id="_2-缓存优化"></span>
<span id="_3-dockerignore-文件"></span>
<span id="cnb-是什么"></span>
<span id="cnb-快速开始"></span>
<span id="对比-docker-vs-cnb"></span>
<span id="heroku-支持-cnb"></span>
<span id="google-cloud-run-支持-docker"></span>
<span id="aws-支持-docker"></span>
<span id="docker-常用命令"></span>
<span id="问题1-镜像太大"></span>
<span id="问题2-容器无法访问-gpu"></span>
<span id="问题3-容器启动缓慢"></span>

旧标题内容已按问题归入上方说明。返回[附录首页](README.md)选择当前入口。

</details>
