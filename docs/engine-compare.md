# 新旧引擎小样本对照（3090）

仅在授权的临时本地实例上运行。工具不启动容器、不选择显卡、不安装/下载模型，只对显式给出的 `http://127.0.0.1:端口` 发请求，不使用代理、不跟随跳转。需 Python 3.9+ 标准库、仓库自带合成语料 data/real_prompts.jsonl；不要填生产地址或私有模型路径。标签、模型名会进报告，应使用可公开代号。

## 实机命令

先后启动两版引擎，尽量保持同卡、同一权重/量化、上下文/槽位、外部负载一致。每轮开始时重启实验实例或清理**实验实例**前缀缓存，避免固定语料被上一轮污染。保留镜像 SHA、硬件、模板、引擎参数与指标采集说明，工具不会自动识别这些内容。

```bash
python3 scripts/engine_compare.py http://127.0.0.1:18001 old-model /tmp/old.json --label old --grid '0:1,2;1024:1' --rounds 1 --max-tokens 16 --warmup
python3 scripts/engine_compare.py http://127.0.0.1:18001 new-model /tmp/new.json --label new --grid '0:1,2;1024:1' --rounds 1 --max-tokens 16 --warmup
python3 scripts/engine_compare.py compare /tmp/old.json /tmp/new.json /tmp/diff.json
```

- 冒烟每轮 1 预热 + 4 实测。默认 `--grid '0:1,2,4;1024:1,2' --rounds 2 --max-tokens 32`，共 20 次实测，不预热。--warmup 增加单独请求，失败时不继续压测，留报告并退出 2。输出路径必须不存在。可按模型上下文再加 `8192:1,2`，预留模板、问题和输出空间；填充单位为英文单词数，不承诺 token 长度。
- 每个并发级别为闭环线程池，发起次数 = 并发 × rounds。相同 seed 和选项生成相同请求序列，不保证线程实际抵达顺序。默认每次开头盐不同，--shared 让同单元共用前缀；共享轮同样需要对两版分别运行。temperature=0，默认保留引擎思考和 EOS 约定；只在两端都支持时使用 --no-thinking 与 --ignore-eos。--timeout 默认 90 秒，为 socket 超时并在逐行读取时检查总时长，不是进程硬截止。
- 只存提示词 SHA、采样和数值，不落 prompt、输出文本、原始错误体及指标标签。对照拒绝不同参数、语料摘要、网格或实际请求 SHA。百分比为 (新/旧−1)×100，延迟负值更快，吞吐正值更高。单元有失败则不计算相对变化并退出 2。不同 tokenizer 和模板可能使输入、输出 token 总数不同，见 reported_token_totals_equal，不能将这种变化直接当成引擎提速。

## 统计口径

- 复用 decode_probe.py 的 SSE 约定，忽略 keepalive/纯角色帧，TTFT 为首个非空 content / reasoning_content / reasoning；TPOT = (到 [DONE] 的耗时−TTFT)/(completion_tokens−1)，不足两个输出 token 无值。它是客户端近似而非逐 token 时间戳。P50/P95/P99 使用 nearest-rank，显示有效样本量。冒烟轮的长尾值不得作为 SLA。
- 要求 HTTP 200、非空内容、正常 finish_reason、[DONE] 及正数 usage。断流、缺失、显式零、异常、冲突分开；正数后出现全零会保留两次计量并标记冲突。只汇总完整样本 token 数，分母为该单元全部请求壁钟时间（含失败等待），不含预热和前后指标请求。output_tps 只算输出，total_tps 合计输入和输出。没有成功样本时吞吐空缺，不能当作零性能。
- /metrics 开始与结束各一次，运行中约每 250ms 一次。按单实例读取 vllm 前缀命中、查询、输入、输出、抢占计数器增量和 KV 使用率、在跑、等待采样峰值。指标不可用不阻断模型调用。缺失、重置、非法值、同名重复序列、标签变化单独标记；分母零时命中率为空。未对多 worker 做隐式求和。短请求采样峰值可能低估，其他流量会污染计数器，请核对独立实例与 usage。命中率不证明 Router 订阅事件。
- 自测：`python3 -B scripts/test_engine_compare.py -v`。仅临时回环 HTTP 服务，不连接真实推理端，不代表 GPU 性能。
