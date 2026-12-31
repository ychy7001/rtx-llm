# 公开交付仓维护约定

- 维护硬件推理基线、模型和镜像锁、引擎补丁及验收。站点配置、网关档位映射和业务提示词不在此维护。
- 以 deploy/variants/qwen4.json 为准。baseline 记录已观测状态，不等于 default-delivery。变更使用新版本路径，保留上一套可验证输入。不得为修复检查而盲目更新摘要。
- experimental/ 不参与默认构建。记录上游版本、移除条件和失败样本；上游修复需重新验证。不要直接编辑在线容器。
- 运行 python3 -B tools/check_delivery.py、python3 -B -m unittest discover -s tests、python3 -B scripts/test_engine_compare.py。正式交付另需 --require-default、本地镜像和模型验真、同环境质量与性能验收、可恢复的回退版本。
- 不提交模型、凭据、站点信息、业务 fixture、逐请求正文、推理内容或临时日志。只保留审核过的合成样本、统计和必要证据。
- 旧 scripts/ 与 experiments/ 部分脚本会停止或重建服务。未经批准不运行线上实验、变更默认版本、部署或推送。
