# 原生 Responses 工具回归

输入由调用方在仓外提供，只用无用户数据的合成请求。保留完整 instructions、历史、工具和预置的合成工具结果。每轮独立，不执行或回填工具。工具集合由外部 fixture 指定；仓内单元测试不代替真实工具集合。

- request.json：原生流式 Responses 请求，store=false，input 数组，tools 为已展开的 function 列表，tool_choice=auto，parallel_tool_calls=true，chat_template_kwargs 仅含 enable_thinking=false。不要混入预设采样、seed、历史响应 ID 或原生 reasoning 设置。
- expected.json：如 `{"calls":[{"name":"search","arguments":{"query":"synthetic"}}],"text":""}`。续写如 `{"calls":[],"text":"2"}`。多工具按期望顺序给出完整列表。文本只忽略首尾空白；工具名、解析后参数、数量和顺序均需匹配。
- default 保持缺省采样且关闭思考；off 为 0.7/0.8/top_k 20/presence_penalty 1.5；low、high、xhigh 开启思考并使用 1/0.95/top_k 20/presence_penalty 0；以上显式采样 min_p=0、repetition_penalty=1。greedy 关闭思考且仅指定 temperature=0。

```sh
python3 -B benchmarks/agent.py "$REQUEST" "$EXPECTED" --tool-count 22 --arm low
```

默认只校验输入。仅对已授权、禁外网的本地隔离实例，追加 `--port-url http://127.0.0.1:18020 --repeat 20`，可用 `--key-file` 指向自有 0600 临时密钥。使用 seed 1..N，不重试，异常中止。没有业务工具执行器。使用相同请求摘要和种子做配对；不得用调参组代替独立复测。

输出 JSON 行只含请求指纹、计数、耗时和评分；不保存文本、参数、推理内容或请求 ID。检查唯一完成终态、正文和参数 delta 与完成消息一致性、调用前后字符、拉丁字母数、非必要多调用与严格格式。拉丁字符计数只是诊断指标。首公开事件不等于引擎 TTFT；吞吐和 KV 对照另见[性能工具](engine-compare.md)。有失败退出非零。非流式、Chat、长稳和图像需另行验收。
