# Qwen4 交付与复现

## 事实源

[版本表](../deploy/variants/qwen4.json)绑定 [镜像与模型锁](../models/qwen4/inputs.lock.json)、[视觉产物](../models/qwen4/assembly.json)、[运行清单](../deploy/manifests/qwen4.json)、[容量配置](../deploy/profiles/)与[基础镜像补丁顺序](../upstreams/hyperqwen-qwen4.txt)。镜像包含上游 vLLM 3a3294f 基线上的 PR 71659 和 61 项补丁；不要再应用一遍。此版本无本仓附加补丁。解析器配置是镜像行为记录，不是追加 CLI 参数。原生可编码 low/high/xhigh，关闭思考用 chat_template_kwargs.enable_thinking=false；网关是否开放各档另行核验。

```sh
python3 -B tools/check_delivery.py --plan qwen4-hq-5db33c8 rtx3090-long
python3 -B tools/check_delivery.py --plan qwen4-hq-5db33c8 rtx3090-concurrent
python3 -B tools/check_delivery.py --local-image
```

前两条输出供集成审查的 JSON，不访问引擎。第三条使用 Podman 按本机 ID 核对 linux/amd64、manifest digest 和 revision，不拉取镜像。清单不含设备编号、网络、端口、凭据、宿主路径或站点生命周期；调用方负责这些绑定。共享 KV 不等于槽位数乘最大上下文。等待预热完成并验证真实请求，不能只检查健康端口。

## 模型与视觉装配

仅在空的私有暂存目录进行，不在服务挂载上操作。先审查上游代码和模型授权，自行按锁准备输入，仓库不分发权重、也不自动下载。预留文本、原始切片、视觉目录和镜像所需的磁盘空间。

1. 从锁中 model 的 revision 获取 files 到 `STAGING/text/`，保持相对路径，用实体文件而非下载缓存链接。小文件校验 Git blob 身份，大文件校验 SHA256。五个 40 字节分片为锁定占位文件，不得按大小清理。
2. 从 vision.repo 的 revision 取 vision.file 的闭区间 first..last，保存为 `STAGING/vision.raw`。执行 `python3 -B tools/verify_model.py STAGING`。校验工具只读，不接受文本目录额外文件或软链接。
3. 按锁中 image 的完整 digest 获取镜像并核对身份。按[固定版本装配脚本](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/scripts/add_vision.py)在禁网临时容器中将 text 只读挂载至 /models/text，原始切片只读挂载至 /raw，空输出目录挂载至 /out。在 /app 下以镜像 Python 执行 `RAW=/raw /app/venv/bin/python qwen4/scripts/add_vision.py /models/text /out/vision`。无需使用站点路径。
4. 用 `python3 -B tools/verify_model.py STAGING --vision OUTPUT/vision` 核对视觉权重、合并索引及全部链接。不要解引用指向容器内 /models/text 的链接。实际服务分别只读挂载 text 和装配后的 vision，按计划传递 env 与 command。校验摘要代表内容一致，不是上游签名。

## 发布与回退

- baseline 为观测基线；candidate 为独立候选；default-delivery 只能有一个且必须与 default_variant 一致；retired 只供追溯。实验补丁不自动进入版本表。新版本应保留独立的锁、配置和摘要，不覆盖旧文件。
- 登记正式版本时，qualification 指向 reports/ 下 JSON 并将该文件 SHA256 加入版本 sha256 表。报告需含 image、inputs（除报告自身外的摘要表）、rollback_image（不同 digest）、profiles（以每个配置文件路径为键）。每个配置都要提供 quality、protocol、performance、capacity、vision、packaging、rollback 七项 passed。结构样例见[临时目录测试](../tests/test_delivery.py)，不是已验收记录。
- 合并前执行 `python3 -B tools/check_delivery.py --require-default`，它检查登记一致性，不证明人工结论。必须另审同卡同权重的原始对照，确认工具与格式质量、长尾、近满窗检索、并发吞吐、视觉、预热与显存不过度退化；验证发布镜像可按 digest 拉取，回退镜像及对应权重和配置能重新装配、启动并通过冒烟。不可仅用旧标签声明回退。
- 仓库默认版本不触发站点升级。部署方单独批准、记录实际生效配置与版本；回退同时恢复镜像、权重、装配、环境参数和对应服务配置。
