# Qwen4 引擎包的独立重放

目标是从官方 vLLM wheel 还原 HyperQwen 所修改的 Python 包及其随包二进制，不以 HyperQwen 最终镜像作为构建输入。不是从源码重编 CUDA 扩展，也不是独立 OCI 镜像。不安装模型、不连接服务、不运行外部仓库脚本。参考[测绘报告](../reports/qwen4-sm86-map.md)。

## 输入与命令

Linux，Python 3.12，Git，GNU patch，建议预留 2 GiB 临时空间。所有第三方输入放在仓外。需要 [HyperQwen](https://github.com/syv-ai/HyperQwen) 和 [xgrammar](https://github.com/cpuchip/xgrammar) 本地 Git 对象库，包含[锁文件](../upstreams/qwen4-replay.lock.json)指定的完整提交及 blobs；使用 git show 读取固定提交，不切换分支或读取未提交文件。使用完整本地副本，避免部分克隆隐式获取对象。

从[固定提交的官方索引](https://wheels.vllm.ai/3a3294feba150b371e4b5740206106c8a72099b9/vllm/)下载锁定的 linux x86_64 wheel。首次记录的 wheel SHA256 是本次获取的字节指纹，不代替供应方签名。使用独立普通用户目录，不要指向运行中的服务路径。

```bash
# HQ、XG 为两个源码库；WHEEL 为 .whl 文件；STAGE 必须不存在
python3 -B tools/replay_qwen4.py "$HQ" "$WHEEL" --xgrammar "$XG"
python3 -B tools/replay_qwen4.py "$HQ" "$WHEEL" --xgrammar "$XG" --stage "$STAGE"
python3 -B tools/vllm_tree.py "$STAGE/vllm"
python3 -B tools/replay_qwen4.py "$HQ" "$WHEEL" --xgrammar "$XG" --probe-omissions --json
```

1. 先校验补丁顺序和整组摘要，然后核对完整 wheel、RECORD 与 77 份文件的 SHA256。也可把 WHEEL 换成含 vllm/ 的原始目录做源码子集检查，此模式不导出、不验证整包，package 为 null。
2. 从空临时目录应用 62 步，不接受模糊匹配。每步通过 Python AST 比较类与函数，输出相对路径、符号、上次写入者、文本中的 HQ 变量、头字段缺口、补丁摘要和偏移次数。AST 不包含注释、模块级赋值或动态派发证据。previous_writers 只表示共同写入；omission_failures 是 0 起始的 [被移除步骤, 第一个拒绝步骤]，未指定探测时为 null。
3. 检查 104 个最终文件。完整 wheel 模式合并其余文件并按上游算法生成 stamp，检查整包路径与内容。--stage 仅输出 vllm/ 而非安装环境；失败目录不得使用，也不允许就地覆盖。参考摘要在隔离容器内用同一个 vllm_tree.py 对 /app/venv/lib/python3.12/site-packages/vllm 计算。保留第三方版权；未分发修改后源码、二进制或模型。
4. 可选 --xgrammar 仅重放 cpp/json_schema_converter.cc 和 python/xgrammar/builtin_structural_tag.py 两个文件。编译还需要上游相同提交的子模块（cpptrace、dlpack、googletest）、编译器和构建依赖。TVM FFI 参考版本 0.1.11。旧版本上游文档可能与固定提交的 .gitmodules 不同。

## 从重放到镜像

[0.1.0-rc0 离线构建](rc0.md)把上述输入扩展为独立候选，保留原重放工具作为单独的源码检查入口。

[依赖快照](../upstreams/qwen4-environment.json)记录参考环境的 204 个 Python 包版本和部分系统包，不能作为直接安装清单。新的构建必须固定 CUDA 13.0.3 Ubuntu 24.04 基础镜像与 uv 0.13.9 的平台 digest，保存 apt 和 wheel 的来源与校验和，补齐 xgrammar 子模块与构建环境。不要依赖浮动解析或隐式降级。

隔离验收先把 --stage 输出的 vllm/ 挂载到原依赖环境跑 [上游 CPU 测试清单](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/Dockerfile#L37-L53)，再对独立构建镜像重复。比较入口脚本、xgrammar、自定义算子加载、CUDA Graph、模型及缓存布局，最后做同卡 A/B 质量、性能、稳定性与回退演练。本工具不会更新默认交付或自动向生产应用结果。
