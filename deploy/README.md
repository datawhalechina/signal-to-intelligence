# 在容器中运行教程

容器是可选的实验环境。本机 Python 或 Notebook 能跑通时，可以直接学习。需要用同一套 Linux 环境复现轻量实验时，使用下方 CPU 配置。**GPU 配置未验收**，不作为学习前置。

## 检查配置与构建 CPU 镜像

在仓库根目录运行，默认不需要 `.env`、API Key 或模型权重：

```bash
make docker-check
make docker-up
```

`make docker-check` 只解析 Compose 配置，不启动服务。修改端口、挂载路径或 UID/GID 后，先重新解析配置，再启动。

首次构建会下载基础镜像、系统包和 Python 依赖。构建上下文采用 [.dockerignore](../.dockerignore) 白名单，不发送 `.env`、数据、权重、输出或 Git 历史。基础镜像与依赖范围见 [Dockerfile](Dockerfile)，复现实验时另外保存镜像 ID、基础镜像摘要和实际依赖版本。

若 Debian 下载达到构建超时，先检查网络与代理。在允许使用宿主网络的 Linux 环境，可单独构建，再启动已有镜像：

```bash
docker build --network=host -f deploy/Dockerfile -t signal-to-intelligence:cpu .
docker compose -f deploy/docker-compose.yml up -d --no-build --pull never
```

这只改变本次构建的联网方式，不改变服务运行网络，也不等于修复了 Docker 默认构建网络。该回退路径已在当前工作站用于 CPU 验收；默认网络构建曾在包索引下载处超时。

## 登录与认证

CPU 默认访问 `http://127.0.0.1:8888`。查看本机日志中的随机 token：

```bash
make docker-logs
```

在登录页填写 token，或在本机打开日志中的带 token 链接；不要公开日志或登录链接。Jupyter 默认 token 认证保持开启，见 [Jupyter 安全说明](https://jupyter-server.readthedocs.io/en/latest/operators/security.html)。宿主端口仅绑定回环地址，容器内仍监听 `0.0.0.0` 以供端口映射使用。

## 挂载、用户与输出

[CPU 配置](docker-compose.yml)和[GPU 配置](docker-compose.gpu.yml)将仓库根目录挂载到 `/workspace`，工作目录同为 `/workspace`。相对路径以 Compose 文件所在的 `deploy/` 为基准，`..` 指向仓库根目录；直接使用 `docker compose -f deploy/docker-compose.yml ...` 与 Make 目标含义一致。

容器默认使用 UID/GID 1000，不开放 sudo。Linux 上若宿主用户不同，可设置 `STI_UID` 与 `STI_GID` 后启动，例如：

```bash
STI_UID=1001 STI_GID=1001 make docker-up
```

请用实际用户 ID 替换例值；先核对宿主目录读写权限，不使用 `chmod -R 777`。Jupyter 运行缓存位于临时 HOME，重建容器后会重新生成登录 token；实验输出写到仓库的 `assets/` 或项目 `outputs/`，随绑定挂载保留。

容器可读取已挂载仓库中的文件，私有数据与 `.env` 仍需控制文件权限。不要挂载宿主的敏感目录或 Docker socket。Compose 不自动把 API Key 注入进程；确需 API 时按[API 配置](../docs/appendix/B_api_configuration.md)单独准备，不将凭据烘焙进镜像。

## 在 CPU 容器验证实验

```bash
docker compose -f deploy/docker-compose.yml exec jupyter python code/ch01_dsp/fft_spectrum.py
docker compose -f deploy/docker-compose.yml exec jupyter make test
```

检查终端检测到的频率、宿主 `assets/ch01_fft_spectrum.png` 和测试结果。实验会重新生成该图片；需要保留现有结果时先在临时仓库副本验证。可选依赖未安装时，相应测试允许明确跳过。默认测试不下载模型或调用 API。

若容器内找不到 `pyproject.toml`、`code/` 或 `tests/`，先查仓库挂载和工作目录。Notebook 能打开后，再确认文件写入宿主上的预期位置，并能重新读取。

## GPU 按需启动

**状态：未验收。** 已有 GPU Compose 配置，但未完成 GPU 镜像与设备验收。下方是保留的启动入口，等有具体设备和复现任务后再验证。

先核对 NVIDIA 驱动、容器工具链与 PyTorch/CUDA 兼容性。默认 GPU 基础镜像是配置中的历史版本，不保证适配新显卡；按项目运行记录选择后，可通过 `STI_GPU_BASE_IMAGE` 指定已核对的镜像。

```bash
make docker-up-gpu
make docker-logs-gpu
```

GPU 默认宿主端口为 `8889`，登录地址 `http://127.0.0.1:8889`，token 取 GPU 服务日志。CPU/GPU 项目名、服务与端口分开；用 `STI_CPU_PORT` 或 `STI_GPU_PORT` 修改对应端口。

模型缓存默认不挂载宿主 home。已准备的权重可从仓库 `data/` 等目录读取；外部缓存需显式增加受控挂载，并核对版本、所有者与许可。真实 GPU 推理、显存和功耗分别验证。

## 停止服务

```bash
make docker-down
```

该命令停止并移除两套配置所属容器和网络，不删除绑定挂载的实验输出，也不删除镜像。停止前保存 Notebook；需要重启时再次运行对应启动目标。

## 验收范围

配置解析通过不表示镜像能构建、Notebook 能登录、数据能持久化或实验能运行。记录 CPU 验收时，至少保留镜像摘要、Python 版本、挂载位置和实验／测试结果。CPU 验收不覆盖 GPU，也不代表任意机器都能用默认网络构建。
