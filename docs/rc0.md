# RTX-LLM 0.1.0-rc0：Qwen4 独立构建

研究候选，目标是复现现有行为，**不改变默认交付**。Linux amd64、Ubuntu 24.04、Python 3.12、Git、GNU patch、Podman，建议至少 35 GiB 可用空间。只在隔离目录操作，不需要模型、GPU、站点配置或运行中的推理服务。

## 独立的范围

- 从 NVIDIA CUDA 13.0.3 base 和 Astral uv 0.13.9 的平台 digest 开始，不使用 HyperQwen 成品镜像、虚拟环境或容器层作为构建输入。固定在 [Containerfile](../engine/qwen4/Containerfile)。
- 仍使用 HyperQwen [固定提交](https://github.com/syv-ai/HyperQwen/tree/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49) 的启动器、测试、补丁和模型格式。沿用 [vLLM 官方 wheel 和 62 步重放](engine-replay.md)，不是自行编译 CUDA 内核。先安装原 wheel 以保留入口和元数据，再覆盖重放包。原始 RECORD 不描述改后的文件，以整树校验为准。
- xgrammar 从 [固定提交](https://github.com/cpuchip/xgrammar/tree/fa893f0cc2d117e51218e55ea5b0d88579741bf7) 和 3 个 gitlink 归档，应用 2 份修补。构建环境和运行环境都用 apache-tvm-ffi 0.1.11。无 Git 元数据的构建显式采用原 SCM 版本标签，标签不是源码证明。每次记录产出指纹，不承诺二进制逐字节再现。
- 系统包来自 Ubuntu Noble 和 NVIDIA 的签名仓库；wheel 摘要来自 PyPI。锁是本次审计的输入指纹，不是第三方签名，也不保证历史包永久在线。保留第三方许可；不随仓分发模型、第三方源码包及二进制。对外发布前需另核许可、来源和安全更新。

## 准备输入

按[重放说明](engine-replay.md)准备 HQ、XG、WHEEL；XG 另需在 3rdparty/{cpptrace,dlpack,googletest} 各自的 Git 对象库中备好相应提交。用独立检出目录在固定提交初始化子模块，不更改共享工作树。DEBS、WH、CTX 是仓外绝对路径，前两者起初为空，CTX 必须不存在。

```bash
recipe=engine/qwen4
base=$(awk '/^FROM .* AS base$/ {print $2}' "$recipe/Containerfile")
uv_image=$(awk '/^FROM .* AS uv$/ {print $2}' "$recipe/Containerfile")
podman pull "$base"
podman pull "$uv_image"
podman run --rm --pull=never -v "$DEBS:/var/cache/apt/archives" "$base" bash -ec '
  sed -i "s|http://|https://|g" /etc/apt/sources.list.d/ubuntu.sources
  apt-get -o APT::Update::Error-Mode=any update
  apt-get install --download-only -y --no-install-recommends python3.12 python3.12-dev \
    cuda-nvcc-13-0=13.0.88-1 cuda-cudart-dev-13-0=13.0.96-1 libcurand-dev-13-0=10.4.0.35-1 \
    build-essential patch curl ca-certificates git'
python3.12 -m pip download --index-url https://pypi.org/simple --dest "$WH" \
  --require-hashes --only-binary=:all: --no-deps -r "$recipe/build.lock"
python3.12 -m pip download --index-url https://pypi.org/simple --dest "$WH" \
  --require-hashes --only-binary=:all: --no-deps -r "$recipe/runtime.lock"
```

两个 Python 环境分别下载，不能合并解析（例如 setuptools 版本不同）。保留一份公共 wheel，每个锁定包版本只允许一个兼容制品。系统仓库会滚动，若文件名或摘要变更，用保存的 [105 个锁定 deb](../engine/qwen4/debs.sha256) 或相应历史快照，不能自动更新摘要。

## 断网组装

```bash
python3.12 -B tools/stage_rc0.py "$HQ" "$XG" "$WHEEL" "$DEBS" "$WH" "$CTX"
podman build --no-cache --pull=never --network=none --format=oci \
  --cpu-period=100000 --cpu-quota=300000 --memory=7g \
  -t localhost/rtx-llm:qwen4-0.1.0-rc0 "$CTX"
```

只使用命令成功生成的完整目录，不复用失败目录。不要在生成后编辑输入。禁用构建缓存以免 bind mount 内容变化被旧层遮蔽。镜像只在本机构建，未设置自动推送或部署。上游默认入口会获取缺失的模型，**不要直接运行默认命令做自检**。

[验真](../engine/qwen4/verify.py)检查 CPython、204 个包、CUDA 版 Torch、JSON 实现、vLLM 整树、xgrammar 模板和已映射的动态库。[CPU 门禁](../engine/qwen4/smoke.sh)另跑语法测试、9 个 Python 脚本、nvcc 选项、非法 K 及模拟 Hub 的入口测试。无 GPU 时不能据此判断自定义算子或 CUDA Graph 可用。

## 首次离线实测

以下是本地一次构建，不是可拉取的发布物。参考镜像见[登记清单](../deploy/manifests/qwen4.json)。候选本地 image ID 为 `cf6b8ae15924e3329478be579c588c8f2c9edeef1112ff141dac7a03c2e980f7`，不是注册表拉取摘要。

|项目|参考|候选|
|---|---|---|
|Podman 报告镜像字节数|11,581,766,235|10,962,740,380|
|系统包|212|212，同名，38 项修订不同，包括 glibc、Python、binutils；CUDA 编译工具版本未变|
|Python 分发包 / Torch|204 / 2.14.0+cu130|204 项版本相同 / 2.14.0+cu130|
|vLLM 整树|6,703 文件（12 个 .so）|路径及内容 SHA256 与[锁](../upstreams/qwen4-replay.lock.json)一致|
|xgrammar 动态库 SHA256 前 16 位|1a6ffb753c0a5ef8|c8d14f3e18eb9a53；两端语法 8/8|
|两套配置 dry run|long 180224 / 8；concurrent 32768 / 16|禁用预热，拦截 exec，参数和 HQ_* 变量摘要逐配置相同，strict=parameter|
|合成解析器回放|8 组 × 4 个分片宽度|32/32 与参考结果相同，**不是** 32/32 正确|

候选构建内的 69 项 unittest、JSON 编码断言、错误参数和模拟入口的 50 项检查通过。CPU 测试有 CUDA 不可用和 vllm._C 导入告警。另在无设备节点、只读挂载 libcuda.so.1 时，两端均可导入 _C_stable_libtorch、_moe_C_stable_libtorch、FA2 扩展，torch.cuda.is_initialized() 为假。只证明动态链接，不证明内核执行。

两端均为：流式正文 32/32、非流式正文 16/32、两种正文相同 16/32、两个路径的工具调用各 32/32。差异见工具后正文、调用间正文等组合，4 个分片宽度均出现。这里是固定合成 token 的解析检查，不是独立生成试验或线上概率。没有修复既有解析差异，也不能据此判定英文前言是思考泄漏。

## 放行边界

参考镜像的 vLLM 元数据要求 xgrammar==0.2.9，实际使用带修补的 0.2.9.dev25+gfa893f0cc.d20261214。保留此已知冲突，不把版本清单匹配写成依赖检查通过。正式放行前核查这一偏差和系统包差异。

在独占 SM86 24 GiB 环境做同卡 A/B：只换镜像，保持模型、视觉装配、两套 profile、缓存冷热及到达序列一致，独立缓存目录。先核对加载、显存、Graph、KV 和长上下文，再按 [Agent 回归](agent.md)与[性能方案](engine-compare.md)测工具、严格格式、流式完成、TTFT、TPOT、并发和吞吐。不得记录隐藏推理内容。未达标即淘汰候选，保留已锁定的参考版本；禁止通过切换默认档或降级掩盖失败。
