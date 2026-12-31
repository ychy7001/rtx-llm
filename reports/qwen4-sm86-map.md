# Qwen4 SM86：引擎接管前的补丁测绘

2026-12-31，适用 [Qwen4 两套 3090 配置](../deploy/variants/qwen4.json)，不是 4090 或其他模型的运行结论。仅做源码重放、容器内 CPU 检查和静态分支判断。未运行 GPU，未更改默认交付。复现见[操作手册](../docs/engine-replay.md)。

## 复现边界

- 独立输入：[官方 vLLM wheel 索引](https://wheels.vllm.ai/3a3294feba150b371e4b5740206106c8a72099b9/vllm/)、[HyperQwen 5db33c8](https://github.com/syv-ai/HyperQwen/tree/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4) 中的 PR 快照、61 项补丁。77 个输入文件 + 27 个新增文件，104 个逐文件 SHA256 均与基线镜像相符。GNU patch 零 fuzz；58 有一处行号偏移，最终内容相同。
- 整包复核：vllm/ 下 6703 个文件，含 4075 个 Python 文件、12 个 .so 和原有补丁 stamp。相对路径与内容摘要同为 `4127bc755864f917a464170f537d66449fc7270020756a40d6499b8e1c2ff091`。排除 pyc，不检查权限、时间戳、dist-info 及其他软件包。二进制来自官方 wheel，不是本项目编译。
- xgrammar 另从 [固定提交](https://github.com/cpuchip/xgrammar/commit/fa893f0cc2d117e51218e55ea5b0d88579741bf7) 应用两份补丁。Python 模板和镜像一致；C++ 仅核对重放源码。用重建的 vllm/ 覆盖挂载到原镜像的只读隔离容器中，上游 Dockerfile 的 9 个 Python 脚本均退出 0（69 项 unittest 加 JSON 编码断言），已有 xgrammar 自检 8 例通过。无 GPU 环境有 CUDA 和 vllm._C 加载告警；不是内核执行证明。
- 39 个文件被多个补丁写入，48 步触及前序修改过的文件。modelopt.py 有 8 个写入者，nvidia/model.py 有 7 个，调度器 scheduler.py 有 4 个。单独去掉每一步、从头应用其他步骤，20 组出现后续拒绝，42 组文本可应用。后者不证明可删除，可能缺模块、符号或运行语义。完整路径、类/函数与前一写入者由 --json 生成。
- 静态比对 [vLLM dabe2a5](https://github.com/vllm-project/vllm/tree/dabe2a512f5d57022c129a61c67e48a7ddb8c6ad/vllm)：104 个路径中，7 个相同 Git blob、76 个同路径不同内容、21 个无同名文件。只比较文件身份，路径变化不证明能力消失。相同者包括 parser/qwen4.py、tool_parsers/qwen4_engine_tool_parser.py、reasoning/qwen4_engine_reasoning_parser.py，不能推断公共 ParserEngine 或端点行为相同。

## 优先检查的上游变化

- [#71659](https://github.com/vllm-project/vllm/pull/71659) 已合入，但此处应用的是 90d317c06 上的 vllm/ 子集；新基线不应再盲打 00。01 是旧 wheel 的二进制接口适配，换 wheel 时要重新验证。
- 42 对应 [#63139](https://github.com/vllm-project/vllm/pull/63139) 中 scatter_states.py 部分。补丁目标 blob f7f94cd84 与合并提交对应文件一致；[新上游](https://github.com/vllm-project/vllm/blob/dabe2a512f5d57022c129a61c67e48a7ddb8c6ad/vllm/model_executor/layers/mamba/ops/scatter_states.py#L49) 仍有空块掩码。升版候选先测原版空块写入，不从旧基线移除。
- 59 对应 [#73042](https://github.com/vllm-project/vllm/pull/73042)，[非流式尾文修复 #72084](https://github.com/vllm-project/vllm/pull/72084) 属独立议题，核查时两者仍开放。后者不在 62 步内。其余步骤未逐个证明上游有无等价实现；47、50、53、58、61 缺少一项或多项来源/退役头字段，升级需补审。
- 每个条目以链接的固定源码为出处。默认保留，退役条件为新版本以同一权重和负载通过对应风险项、质量及性能验收。不能仅按上游是否合并、共享文件计数或静态开关裁剪。

## 两套配置的覆盖判断

用原 serve.sh 禁用预热，以拦截 exec 的方式离线观察参数。两套均为 conc、W4 GDN、INT8 状态、FP8 KV、Marlin、长 prompt 分块预算 1024、间隔 4、parameter 严格度、无前缀缓存；序列上限为 8 和 16。HQ_MOE_SHARE=17:0.9 的实际请求数门槛高于两者，图填充行不是请求。KV=fp8 不等于索引器 FP8：QSAIndexer 传入的 auto 默认值是 bf16。LOW_RAM 针对 n-gram，并非 HOST_KV。

基础：公共模型或构建机制（2）；配置：启动参数直接选择（6）；条件：还取决于批次、形状、后端或请求（23）；关闭：表内目标特性不满足当前配置（31）。不是内核调用次数；关闭的补丁也可能改变公共接口或其他路径。末列是去掉本行时第一个拒绝的后续步骤 ID，横线仅表示无文本拒绝。

|ID|补丁|判定|功能/触发条件|风险与复核|文件数|首拒|
|---:|---|---|---|---|---:|---:|
|0|[pr71659-vllm](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/base/pr71659-vllm.diff)|基础|Qwen4 模型、渲染器、解析器、算子等注册|缺模型或接口漂移；对齐 #71659 后做端到端回归|48|1|
|1|[wheel-no-enable-pdl](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/wheel-no-enable-pdl.patch)|条件|GDN MTP 编译算子缺 enable_pdl 参数|ABI 失配；与 wheel 同升并重测 MTP|1|-|
|2|[embed-quant-host](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/embed-quant-host.patch)|配置|NVFP4 embedding 与主机驻留 HQ_EMBED_HOST=1|显存和 PCIe 带宽；验证加载与长文吞吐|2|-|
|3|[mtp-share-target-heads](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/mtp-share-target-heads.patch)|关闭|MTP 复用主模型输出头|草稿额外驻留；开 MTP 前核对权重共享|1|-|
|4|[w8a16-triton](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/w8a16-triton.patch)|条件|SM86 INT8 dense 的 W8A16 Triton 路径|分块舍入；按形状对齐参考 GEMM|2|15|
|5|[mtp-draft-vocab](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/mtp-draft-vocab.patch)|关闭|MTP 草稿裁剪词表|接受率变化；重验中英混合任务|1|22|
|6|[small-linear](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/small-linear.patch)|条件|SM86 小型 BF16 linear 拆 K|路由与门控误差；检查 top-k 集合|2|25|
|7|[gemma-norms](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/gemma-norms.patch)|条件|SM86 Gemma RMSNorm 和 GDN 门控归一化|残差与浮点误差；对齐逐层输出|2|-|
|8|[hc-sm86](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/hc-sm86.patch)|配置|HC 权重 INT8，并按形状融合上下投影|量化漂移；检查长序列误差和显存|2|20|
|9|[moe-align-small](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/moe-align-small.patch)|条件|少量路由行的单 CTA MoE 排列|错行；比对 token 到专家映射|2|32|
|10|[moe-fp4-decode](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/moe-fp4-decode.patch)|条件|Marlin NVFP4 专家小批 decode|布局与形状敏感；逐专家比对|2|-|
|11|[gdn-spec-replay](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/gdn-spec-replay.patch)|关闭|投机解码用输入环重放 GDN 状态|拒绝草稿后状态污染；验证回退|3|21|
|12|[gdn-state-index-batch](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/gdn-state-index-batch.patch)|条件|合并多 GDN 层的状态索引拷贝|批次错配；验证变批和抢占|2|33|
|13|[kv-grouping](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/kv-grouping.patch)|配置|GDN 两层分组、注意力块 112|影响 KV 容量；重验满窗和抢占|1|40|
|14|[sampler-topk](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/sampler-topk.patch)|条件|小 top-k 批处理快速采样|采样分布偏移；贪心和随机分开测|2|26|
|15|[lm-head-screen](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/lm-head-screen.patch)|关闭|LM head 候选筛选，HQ_LM_SCREEN=0|候选遗漏和显存；比较完整词表|5|19|
|16|[phase-timing](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/phase-timing.patch)|关闭|阶段计时和 KV 诊断|扰动延迟；诊断与验收分开|3|-|
|17|[prompt-logprobs-chunk](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/prompt-logprobs-chunk.patch)|条件|请求 prompt logprobs 时每 128 行分块|峰值显存；核对每个位置|1|-|
|18|[hq-compile-hash](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/hq-compile-hash.patch)|基础|HQ 环境变量加入编译缓存键|旧图误用；变更配置后检查缓存隔离|1|-|
|19|[w4-gdn](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/w4-gdn.patch)|配置|GDN 输入输出投影使用 W4 sidecar|权重不匹配；校验 sidecar 和逐层误差|3|29|
|20|[hc-large-m](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/hc-large-m.patch)|条件|较大 token 批的 HC launch 参数|吞吐倒退；覆盖边界尺寸|1|24|
|21|[gdn-state-int8](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/gdn-state-int8.patch)|配置|GDN 递归状态 INT8、分块缩放|长程累积误差；逐步核对状态|2|-|
|22|[mtp-draft-screen](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/mtp-draft-screen.patch)|关闭|MTP 草稿头筛选|接受率变化；先验草稿分布|1|-|
|23|[qsa-prepare-sm86](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/qsa-prepare-sm86.patch)|条件|SM86 FP8 QSA 融合准备|软件编码误差；核对压缩和写入|3|58|
|24|[hc-mid-m](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/hc-mid-m.patch)|条件|中等 token 批 HC 流水|跨 CTA 归约；变长批对齐|1|-|
|25|[gemm-mid-m](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/gemm-mid-m.patch)|条件|中等行数 skinny linear 与 INT8 GEMM|切换边界差异；跨尺寸比较|2|31|
|26|[sampler-raw](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/sampler-raw.patch)|条件|快速采样直接读低精度 logits|温度及惩罚语义；固定种子配对|2|-|
|27|[screen-launch](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/screen-launch.patch)|关闭|LM 筛选器 launch 调整|正确性依赖筛选器；不开启|1|56|
|28|[gdn-state-int8-prefill](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/gdn-state-int8-prefill.patch)|条件|INT8 GDN prefill 自动后端选择|非 SM86 尤需验证；比较初始状态|1|-|
|29|[w4-calibration-tp](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/w4-calibration-tp.patch)|条件|W4 校准与 TP sidecar 分片|单卡不校准；校验加载分支|2|-|
|30|[kv-alloc-fastpath](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/kv-alloc-fastpath.patch)|条件|已有 KV 块足够时跳过分配规划|漏分配；check 模式验证抢占和页边界|2|-|
|31|[w8-splitk-order](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/w8-splitk-order.patch)|条件|INT8 split-K 固定顺序归约|规避原子加顺序抖动；重复对照|1|-|
|32|[moe-align-order](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/moe-align-order.patch)|条件|大批 MoE 路由行固定顺序|复现性与排序开销；验证行顺序|2|-|
|33|[mamba-md-reuse](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/mamba-md-reuse.patch)|条件|同批 FULL graph decode 复用 Mamba 元数据|过期索引；检查批次切换|3|-|
|34|[moe-share](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/moe-share.patch)|关闭|专家共享要求至少 17 个请求|会改变路由；不为提速主动降低阈值|3|-|
|35|[gdn-replay-conv-window](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/gdn-replay-conv-window.patch)|关闭|投机重放的卷积窗口修复|拒绝和混合 prefill 后历史错误|1|-|
|36|[qsa-topk-order](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/qsa-topk-order.patch)|条件|长上下文 QSA top-k 顺序稳定化|边界 tie 与后端差异；比较选块|3|-|
|37|[moe-managed](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/moe-managed.patch)|关闭|CUDA 托管专家权重|缺页抖动；需确认驱动和常驻集|2|-|
|38|[lm-head-screen-tp](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/lm-head-screen-tp.patch)|关闭|分片 LM head 跳过筛选|TP 词表聚合；当前 TP1|1|-|
|39|[gdn-replay-prefix-cache](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/gdn-replay-prefix-cache.patch)|关闭|投机 GDN 重放与前缀缓存结合|错误命中；需验证状态快照|5|-|
|40|[dflash2-drafter](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/dflash2-drafter.patch)|关闭|DFlash2 草稿器及隐藏层抽取|附加权重与精度；独立验收|2|-|
|41|[spec-adapt-k](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/spec-adapt-k.patch)|关闭|动态调整投机长度|负载震荡；看接受率及尾延迟|5|46|
|42|[gdn-null-state-scatter](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/gdn-null-state-scatter.patch)|条件|GDN scatter 屏蔽空块 #63139|共享状态污染；优先评估退役|1|-|
|43|[dflash2-draft-fast](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/dflash2-draft-fast.patch)|关闭|DFlash2 草稿投影与输出筛选|草稿精度；先验兼容|3|-|
|44|[hisparse-sm86](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/hisparse-sm86.patch)|关闭|SM86 HiSparse 主机 KV|主机池与页容量；非 LOW_RAM 的同义项|3|-|
|45|[hisparse-prefill-rows](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/hisparse-prefill-rows.patch)|关闭|主机 KV prefill 分段搬运|拷贝和行索引；测长序列|1|-|
|46|[spec-lookup](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/spec-lookup.patch)|关闭|按历史匹配构建投机草稿|重复文本偏差；测编辑和非重复任务|8|47|
|47|[spec-lookup-places](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/spec-lookup-places.patch)|关闭|投机匹配的位置索引|索引一致性；覆盖边界|2|-|
|48|[hisparse-sm86-mtp-slice](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/hisparse-sm86-mtp-slice.patch)|关闭|主机 KV 下扩大 MTP 切片|共享内存限制；核对多草稿|1|50|
|49|[gdn-replay-host-kv](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/gdn-replay-host-kv.patch)|关闭|主机 KV 的 GDN 投机重放|状态错位；联合验证|1|-|
|50|[hisparse-pass-count](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/hisparse-pass-count.patch)|关闭|HiSparse 多次分批处理|尾批遗漏；覆盖非整除长度|1|-|
|51|[hisparse-host-alloc](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/hisparse-host-alloc.patch)|关闭|HiSparse 主机内存分配|地址映射依赖平台；验证读写|2|-|
|52|[xgrammar-unique-items](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/xgrammar-unique-items.patch)|关闭|HQ_UNIQUE_ITEMS 允许但不强制唯一|不可视为严格约束；默认不开启|1|-|
|53|[hisparse-per-group-offload](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/hisparse-per-group-offload.patch)|关闭|HiSparse 分组 CPU 卸载|主机预算和页布局；验证换入换出|4|54|
|54|[hisparse-per-group-offload-fixes](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/hisparse-per-group-offload-fixes.patch)|关闭|分组卸载地址、空存储及部分失败处理|静默错页；检查部分成功恢复|2|-|
|55|[prefill-interval-chunks](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/prefill-interval-chunks.patch)|配置|间隔 4 下长 prompt 分块可连续调度|短问尾延迟与长任务公平性；持续混载验证|2|-|
|56|[head-block](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/head-block.patch)|关闭|屏蔽中日韩输出词表|中文业务不可启用|5|-|
|57|[qsa-nvfp4-sm86](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/qsa-nvfp4-sm86.patch)|关闭|SM86 QSA K/V 采用 NVFP4|本配置 KV=fp8；需重测长上下文|4|-|
|58|[qsa-indexer-fp8-sm86](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/qsa-indexer-fp8-sm86.patch)|关闭|SM86 QSA 索引器键独立使用 FP8|与 KV=fp8 不同；核对 indexer_kv_dtype|3|-|
|59|[marlin-moe-w13-scales](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/marlin-moe-w13-scales.patch)|条件|Marlin WNA16 w13 scale 排列修复 #73042|仅相关整数权重路径；本版专家 NVFP4|1|-|
|60|[moe-int4-experts](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/moe-int4-experts.patch)|关闭|ModelOpt INT4 专家|不同权重格式；不能替换本版 NVFP4|1|-|
|61|[hisparse-resident-import-cap](https://github.com/syv-ai/HyperQwen/blob/5db33c8ecd7c6ff2efb3dda5b63a89371582ce49/qwen4/patches/hisparse-resident-import-cap.patch)|关闭|限制 HiSparse 导入后尾页预留|长尾准入停滞；仅主机分层路径|1|-|

## 下一步

独立构建先锁定 CUDA 基础镜像、uv、APT 与 wheels 的制品哈希，重建 xgrammar 二进制并验证严格语法。保留当前交付作 A，独立组装为 B。A/B 通过后再建优化版 C。第一组建议在相同到达序列下隔离 55 的长分块调度影响；单独评估 30 的 KV 分配检查和 33 的元数据复用，不同时切换量化或缓存布局。记录排队、TTFT、TPOT、长任务进展、有效吞吐、抢占、显存和精度。
