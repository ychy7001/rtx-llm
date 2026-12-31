# RTX-LLM

[English](README.en.md) · [交付与复现](docs/delivery.md) · [Agent 回归](docs/agent.md) · [性能对照](docs/engine-compare.md)

面向消费级 NVIDIA GPU 的推理引擎交付仓。维护可核对的引擎镜像、模型与视觉装配、运行配置和验收工具。站点部署、网关策略和业务提示词由调用方维护。本项目不是 NVIDIA、Qwen 或 vLLM 官方发布。

## 交付状态

[候选镜像构建](docs/rc0.md) · [引擎源码重放](docs/engine-replay.md) · [Qwen4 SM86 补丁测绘](reports/qwen4-sm86-map.md)。0.1.0-rc0 为隔离研究候选，不是默认交付版本。

[SM86 研究进度与待验证问题](reports/qwen4-sm86-drift.md) · [隔离实验协议](experimental/drift/README.md)。研究工具不参与默认构建。

[Qwen4-35B-A3B / HyperQwen](deploy/variants/qwen4.json) 已登记为 **baseline**，尚无通过正式验收的默认版本。两套 RTX 3090 24 GiB 配置使用同一镜像和权重，槽位共享 KV，不能按每槽满窗计算容量。

|配置|上下文上限|槽位|共享 KV 字节|
|---|---:|---:|---:|
|[rtx3090-long](deploy/profiles/rtx3090-long.json)|180224|8|2140000000|
|[rtx3090-concurrent](deploy/profiles/rtx3090-concurrent.json)|32768|16|1600000000|

## 离线检查

Linux，Python 3.10+，标准库。以下命令无需权重、GPU 或生产端点；引擎工具自测只创建临时回环服务。

```sh
python3 -B tools/check_delivery.py
python3 -B tools/check_delivery.py --plan qwen4-hq-5db33c8 rtx3090-long
python3 -B -m unittest discover -s tests
python3 -B scripts/test_engine_compare.py
```

已有本机 Podman 镜像可加 `--local-image`。正式发布另需 `--require-default`，目前应拒绝。模型校验与运行计划见[交付手册](docs/delivery.md)。[工具边界实验](reports/qwen4-boundaries.md)未放行，不进入原版镜像。

## 历史实验

[Qwen3.8 调优索引](docs/qwen38-history.md)保留 [RTX 3090 单卡](docs/rtx3090/tuning.md) 和 [RTX 4090 48G 四卡 DP4](docs/rtx4090/decision.md) 历史数据，不作为当前交付配置。已清理有完整 raw JSON 的 78 份重复压测控制台日志，保留指标、失败记录、时间线和原始实验结论。旧版部署脚本可能停止已有容器，不是当前安装入口。

仓库代码采用 [Apache-2.0](LICENSE)。模型、镜像及上游组件各自遵循其许可。
