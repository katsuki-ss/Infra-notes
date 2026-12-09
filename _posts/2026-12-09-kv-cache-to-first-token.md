---
layout: post
title: "从 KV cache 到首个 token，一条大模型推理请求如何执行？"
---

一条 8192 token 的提示词，需要多少 KV cache？假设模型有 32 层、32 个查询头，每个头 128 维，缓存使用 BF16。采用 MHA 时，这条请求占用 4 GiB 的 KV cache。换成 8 个 KV 头的 GQA，同样的请求只占 1 GiB。在 P/D 解耦部署中，这 1 GiB 还可能需要从 prefill 实例传到 decode 实例。于是，一个显存问题也成了延迟问题。

## 1. MHA、GQA、MQA 和 MLA 分别缓存什么

在因果自注意力中，生成下一个 token 时，当前位置的 query（Q）需要与前面各位置的 key（K）计算注意力分数，再按权重汇总对应的 value（V）。历史位置的 K、V 在后续生成中可以复用，因此每层会把它们缓存下来。历史 Q 已经完成了对应位置的查询，后续步骤可以省去这部分缓存。

对 MHA、GQA 和 MQA，假设每层配置相同，K 和 V 的头维度相等，缓存精度也相同，则有

```text
KV cache 字节数 = 总缓存 token 数 × 层数 × 2 × KV 头数 × 每头维度 × 每元素字节数
```

其中的 2 来自 K 和 V 两份张量。一次处理多条请求时，总缓存 token 数取各条请求当前已缓存长度之和。例如两条请求分别缓存了 1000 和 3000 个 token，就按 4000 个 token 计算。下表按单条 8192 token 的请求计算，BF16 每元素占 2 字节。

| 注意力结构 | 每个 token 在每层缓存什么 | 每个 token 跨 32 层 | 8192 个 token |
|---|---|---:|---:|
| MHA，多头注意力 | 32 个查询头各有一组 K、V | 512 KiB | 4 GiB |
| GQA，分组查询注意力 | 8 组 K、V，每 4 个查询头共享一组 | 128 KiB | 1 GiB |
| MQA，多查询注意力 | 32 个查询头共享一组 K、V | 16 KiB | 128 MiB |
| MLA，多头潜在注意力 | 512 维 KV 潜向量和 64 维 RoPE 键分量 | 36 KiB | 288 MiB |

以 GQA 为例，每层每个 token 存 `2 × 8 × 128 × 2 = 4096` 字节，32 层合计 128 KiB，再乘 8192，恰好是 1 GiB。MHA、GQA、MQA 的查询头数在这个例子里一直是 32，显存差距来自**实际保存多少组 K、V**。[GQA 论文](https://arxiv.org/abs/2305.13245)

MLA 的算法要单独看。以 DeepSeek 的压缩缓存实现为例，内容相关的 K、V 共用一个低维潜向量，旋转位置编码（RoPE）所需的键分量单独保存。每层每个 token 缓存 `(512 + 64) × 2 = 1152` 字节，最后的 2 是 BF16 的字节数。表中只借用这两个维度，并统一按 32 层比较。在这组参数下，MLA 的缓存比 8 头 GQA 小，比单 KV 头的 MQA 大。[DeepSeek-V3 推理实现](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)

这些数值是未共享前缀时、跨全模型的逻辑缓存量。估算实际单卡占用，还要看引擎如何分片或复制 KV、多少请求共享已缓存前缀，以及分配的缓存块中有多少空位。

## 2. P/D 解耦时，第一个 token 从哪里来

Prefill 可以并行处理许多输入位置，长 prompt 往往能充分利用 GPU 的矩阵计算能力。常规 decode 每步为每条序列追加一个 token，在小批量下往往受显存带宽限制。把两个阶段拆到不同实例，可以分别调整批量和卡数，也能减少长 prompt 对正在流式输出的请求的干扰。代价是两端要交接 KV。

设提示词为 `x₁ … xₙ`，模型的前两个输出为 `y₁` 和 `y₂`。一次标准的自回归生成会经历下面三步。

| 步骤 | 模型做了什么 | 此时缓存了什么 |
|---|---|---|
| 对 prompt 做完整 prefill | 处理 `x₁ … xₙ`，最后位置的 logits 给出 `y₁` 的预测分数 | `x₁ … xₙ` 的 KV |
| 选择首个 token | 对这组 logits 做贪心选择或采样，得到 `y₁` | 仍是 prompt 的 KV |
| 做一次增量 decode | 把 `y₁` 喂回模型，用已有 KV 算出预测 `y₂` 的 logits | 此时才追加 `y₁` 的 KV |

**完整 prefill 已能提供选择首个输出 token 所需的 logits。** P/D 解耦把两个阶段部署在不同的计算资源上，首 token 在哪台机器选出、何时发给客户端，取决于交接协议。DistServe 的 P 实例直接选出 `y₁`，把它和 prompt KV 交给 D，D 从预测 `y₂` 开始。SGLang 的解耦文档也明确说明 P 实例会采样首个输出 token。[DistServe 论文](https://arxiv.org/html/2401.09670) · [SGLang P/D 解耦文档](https://docs.sglang.ai/advanced_features/pd_disaggregation.html)

### vLLM 跨节点部署时，谁返回首个 token？

**在 vLLM 官方 NIXL 的 P/D 解耦示例中，P 向代理返回内部响应，客户端看到的首个输出 token 由 D 生成，经代理返回。** 代理向 P 发送的请求设置了 `max_tokens=1`。收到响应后，代理只取出 `kv_transfer_params`，把这些 KV 传输参数附到发给 D 的原始请求上。P 响应里的候选 token 不会进入客户端的输出流。[P 端请求参数](https://github.com/vllm-project/vllm/blob/9dd9f1db84cb92bac91bf0aa0723b6a10bbb68e5/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py#L161-L175) · [代理转发逻辑](https://github.com/vllm-project/vllm/blob/9dd9f1db84cb92bac91bf0aa0723b6a10bbb68e5/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py#L228-L254)

D 已经拿到了 prompt 的 KV，为什么还要做一次计算？因为 KV 保存的是各层的键和值，选出 `y₁` 需要最后一个输入位置的 logits。对普通因果注意力模型，即使全部 `N` 个 prompt token 的 KV 都已命中，D 的调度器也会把已计算长度回退到 `N−1`。D 复用前面位置的 KV，只重算最后一个输入 token `xₙ`，用得到的 logits 选出 `y₁`。这也意味着，在这条路径上，等待远端 KV 就绪可能计入客户端的首 token 延迟。[vLLM 调度器源码](https://github.com/vllm-project/vllm/blob/9dd9f1db84cb92bac91bf0aa0723b6a10bbb68e5/vllm/v1/core/sched/scheduler.py#L4023-L4041)

“跨节点”只描述机器的部署位置。如果采用跨节点张量并行（TP）或流水线并行（PP）来运行同一个 vLLM 实例，各节点共同完成一次模型前向计算，首 token 由该实例对外返回。上面的 P→D 交接发生在两个独立实例承担不同推理阶段的部署中。[vLLM 分布式并行文档](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/)

## 3. 用一条时间线读懂 TTFT、ITL 和 TPOT

假设客户端在 0 ms 发出请求，在 300、380、400、420 ms 分别收到 4 个输出 token。以下按每次收到一个 token、使用同一个客户端时钟计算。相邻 token 延迟的常用缩写是 **ITL**（Inter-Token Latency）。

| 指标 | 计算口径 | 这条请求的结果 |
|---|---|---:|
| TTFT，首 token 延迟 | 请求发出到收到首个输出 token | 300 ms |
| ITL，相邻 token 间隔 | 对相邻两个 token 的到达时间逐次作差 | 80、20、20 ms |
| TPOT，单请求平均输出 token 耗时 | 从首个到末个输出 token 的时间，除以输出 token 数减一 | 40 ms/token |

4 个输出只有 3 个相邻间隔，因此 TPOT 为 `(420 − 300) / 3 = 40 ms/token`。只输出 1 个 token 的请求有 TTFT，无法从中估计相邻 token 的平均间隔。这个例子里，用户收到首个 token 后等了 80 ms，只看平均值容易漏掉这次停顿。在多请求压测中，vLLM 对逐请求的 TPOT 和所有相邻间隔的 ITL 分别做统计。前者的 P99 描述尾部请求的平均输出速度，后者的 P99 描述尾部的单次停顿。[vLLM benchmark 统计实现](https://github.com/vllm-project/vllm/blob/9dd9f1db84cb92bac91bf0aa0723b6a10bbb68e5/vllm/benchmarks/serve.py#L678-L686)

这条时间线也解释了 KV 传输的影响。如果 P 先把 `y₁` 发给客户端，D 要等 KV 就绪才能继续，那么未被计算掩盖的传输时间可能落进第一段 ITL。如果服务等到交接完成才发送首 token，同一段等待就可能计入 TTFT。以前面 GQA 的 1 GiB 为例，假设有效传输速率为 50 GiB/s，一次完整传输约需 20 ms。分层传输能与计算重叠，客户端看到的额外等待取决于其中多少落在关键路径上。

## 4. PCP 和 DCP 如何拆分长上下文

这里采用 vLLM 的术语。P/D 解耦讨论 prefill 和 decode 分别由哪些实例执行。上下文并行（Context Parallelism，CP）讨论在同一阶段内，一条请求的上下文如何由多张卡协作处理。

| 方式 | 跨卡拆分的工作 | 主要收益与代价 |
|---|---|---|
| PCP，Prefill Context Parallelism | 把长 prompt 的不同 token 位置分给多卡并行处理。各位置仍需访问因果前缀内的 K、V | 可缩短长 prompt 的 prefill 时间，代价是跨卡交换注意力计算所需的数据 |
| DCP，Decode Context Parallelism | 把历史 KV 按 token 位置分片。每卡计算当前 query 对本地历史的注意力，再合并局部结果 | 可分摊历史 KV 的存储与读取。每个 decode 步都要通信，TPOT 收益取决于上下文长度和互连性能 |

DCP 的合并需要保留 softmax 的归一化信息。如果一张卡上的历史 token 与当前 query 匹配得更强，它在最终输出中的权重就应更大。为此，各卡要结合各分片的归一化因子，对局部注意力输出做加权合并。

以 4 个 KV 头、8 路张量并行（TP）为例，若只沿头维度分配，每个 KV 头会在两张卡上各有一份。vLLM 的这一配置可在原有 8 张卡中使用 DCP=2，让每对卡分担同一 KV 头的不同历史位置，减少重复缓存。部署时应结合模型和注意力后端核对支持的分片方式。[vLLM 上下文并行部署文档](https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/)

## 5. MXFP4、NVFP4 和 SmoothQuant 各自量化什么

MXFP4 和 NVFP4 都用 E2M1 表示单个元素，即 1 位符号、2 位指数、1 位尾数。理解二者的差异，要把一块数据和它共享的缩放因子一起看。

| 格式 | 每块元素数 | 缩放因子 | 平均存储成本，忽略对齐 |
|---|---:|---|---:|
| MXFP4 | 32 | 每块 1 个 E8M0，缩放值取 2 的整数次幂 | 4 + 8/32 = 4.25 bit/元素 |
| NVFP4 | 16 | 每块 1 个 FP8 E4M3，另有每张量 1 个 FP32 缩放因子 | 4 + 8/16 = 4.5 bit/元素，另加 32 bit/张量 |

一个块中出现幅值特别大的数时，同块的其他元素也受这组缩放参数影响。NVFP4 的块更小，E4M3 又能表达更细的缩放值，因而有更多余地贴合局部数值范围。相应地，每个元素分摊的缩放元数据也更多。[OCP MX 格式规范](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) · [NVIDIA NVFP4 说明](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)

**SmoothQuant 是一种面向 INT8 W8A8 的训练后量化方法。** W8A8 表示矩阵乘法的权重和激活都用 8 位表示。大语言模型里，少数输入通道的激活值可能特别大，拉宽量化范围，使大量普通数值只能挤在少数几个量化刻度上。

SmoothQuant 用校准数据为每个输入通道选一个正的缩放因子，组成对角矩阵 D。对线性层 `Y = XW`，有恒等式 `XW = (X D⁻¹)(D W)`。例如，把某一列激活除以 8，同时把权重矩阵对应的一行乘以 8，这个通道对浮点乘积的贡献保持相同。随后再量化，就能把一部分激活离群值带来的量化难度转移到权重上。[SmoothQuant 论文](https://proceedings.mlr.press/v202/xiao23c.html)

回到开头的显存预算，即使模型采用 W8A8，只要服务仍以 BF16 存 KV，8 个 KV 头的那条请求依然需要 1 GiB 的逻辑缓存。要算准这笔账，先从模型配置读出每个 token 要保存哪些张量，再从推理配置确认这些张量以什么精度、分布在哪些卡上。
