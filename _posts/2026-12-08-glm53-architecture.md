---
layout: post
title: "2026-12-08 GLM5.3架构"
---

在 vLLM 的 GLM‑5.3 实现里，**6144 是每个 token 在模型主干上的宽度**。一个 token 进入每层时是 6144 维，层内为了计算注意力和前馈网络，会产生其他维度的中间向量，最后回到 6144 维，再进入下一层。

下面沿用前面讨论的 **vLLM `v0.31.0`、NVIDIA FlashMLA FP8、普通 decode**。假设本轮只有一条请求，按完整 64 个注意力头来写。形状里的第一个 `1` 就是这一个 token。[GLM‑5.3 官方配置](https://huggingface.co/zai-org/GLM-5.3/blob/ba32f8c19c8738e2c57c71798c601d477a7bf844/config.json)

## 一、从 token ID 到 6144 维

最开始输入模型的是一个整数 `token_id`。vLLM 用它从 embedding 表里取出一行：

```text
一个 token_id
    → 从 [154880, 6144] 的词嵌入表取一行
    → hidden_states [1, 6144]
```

`154880` 是词表大小，`6144` 是每个 token 的表示宽度。模型接下来有 **78 层**。我们先跟着这个 `[1,6144]` 走完其中一层。[vLLM 创建 embedding 和 78 层主干](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/models/deepseek_v32/nvidia/model.py#L203-L229)

## 二、进入一层注意力：先分出 Q 和 KV 两条支路

输入先过 RMSNorm，形状仍是 `[1,6144]`。随后，vLLM 做一次融合线性投影，输出 **2624** 个数，再拆成三段：

```text
hidden_states [1,6144]
    → fused_qkv_a_proj
    → [1,2624]
         ├── q_c   [1,2048]   用来生成当前 token 的 Q
         ├── kv_c  [1,512]    当前 token 的压缩 KV 内容
         └── k_pe  [1,64]     当前 token 的 key 位置部分
```

这里 `2624 = 2048 + 512 + 64`。模型先通过学习到的权重把 6144 维**投影**到 2624 维，然后才执行 `split`。[vLLM 投影与拆分源码](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/models/deepseek_v32/attention.py#L286-L295)

### Q 支路：`2048 → 64×256 → 64×576`

| 步骤 | 一个 token 的形状 | 发生了什么 |
| --- | --- | --- |
| Q-B 投影 | `[1,2048] → [1,64,256]` | 生成 64 个注意力头的 query，每头 256 个数 |
| 拆每个头 | `[1,64,192]` 和 `[1,64,64]` | 每头分出 192 维内容部分 `q_nope` 和 64 维位置部分 `q_pe` |
| 吸收 K 的投影 | `[1,64,192] → [1,64,512]` | `q_nope` 逐头乘 `W_UK_T`，使它可以直接和历史 token 的 512 维 latent 打分 |
| 拼接 | `[1,64,512]` 与 `[1,64,64]` → **`[1,64,576]`** | 把吸收后的内容部分和做过 RoPE 的位置部分拼起来 |

**最后的 `[1,64,576]`，就是你项目里 F15 接收的 `Qabs`。** 它有 `64×576=36,864` 个元素，但仍然只描述**一个当前 token**。[Q-B 投影和吸收](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/models/deepseek_v32/attention.py#L405-L429) · [FlashMLA 拼接 Q](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/attention/backends/mla/flashmla_sparse.py#L1355-L1368)

### KV 支路：`512 + 64 → 一个缓存槽`

同一层里，`kv_c[1,512]` 做 RMSNorm，`k_pe[1,64]` 做 RoPE。然后把这个 token 写进**当前层**的 KV cache：

```text
[512 个 FP8 latent | 4 个 FP32 scale | 64 个 BF16 RoPE] = 656 字节
```

这里的 **656 是字节数**。从注意力计算看，这个 token 提供的是 **512 个内容分量 + 64 个位置分量**，本层的 64 个 query 头共享这一份缓存。[vLLM 写入缓存](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/models/deepseek_v32/common/kernels.py#L348-L376)

## 三、F15–F17：从 576 维 query 回到 6144 维主干

接下来，`Qabs` 用来查历史缓存。索引器为这条 query 提供一行候选槽号，配置上限是 **2048 个候选位置**。这里的 `2048` 是候选数量；前面 `q_c` 的 `2048` 是向量宽度，两者恰好数值相同。[索引器配置与实现](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/models/deepseek_v32/attention.py#L65-L96)

| 对应你项目的阶段 | 一个 token 的维度变化 | 为什么 |
| --- | --- | --- |
| **F15：给候选打分** | 每头拿 `576` 维 Q，给每个有效候选算 **1 个分数** | `512` 维内容点积加上 `64` 维 RoPE 点积，得到标量 |
| **F15＋F16：加权并合并** | 64 个头合起来得到 **`Z[1,64,512]`** | 每个分数决定要取多少内容；被加权的内容是 **512 维 latent**，所以每头输出 512 维 |
| **F17 的 V 投影** | `[1,64,512] → [1,64,256]` | 每个头用自己的 `W_UV`，把 512 维 latent 投回 256 维 V |
| **展平** | `[1,64,256] → [1,16384]` | 把 64 个头排成一行，`64×256=16384` |
| **输出投影 `o_proj`** | `[1,16384] → [1,6144]` | 把所有头的信息混合，投回主干宽度，以便与残差相加 |

这里最容易疑惑的是 **576 为什么变成 512**：576 维用来决定“每个历史 token 占多大权重”；真正乘以权重、加到输出里的是 512 维 latent。**64 维 RoPE 已经影响了分数，不会再拼进输出。** [FlashMLA 调用中的 `head_dim_v=512`](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/attention/backends/mla/flashmla_sparse.py#L1243-L1253) · [逐头 V 投影](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/models/deepseek_v32/attention.py#L619-L627) · [`o_proj` 的输入输出维度](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/models/deepseek_v32/attention.py#L253-L269)

## 四、前馈网络：层内再变化一次，输出仍是 6144 维

注意力输出经过残差相加和 RMSNorm，形状仍是 `[1,6144]`。接下来的前馈网络取决于层号：

| 哪些层 | 一个 token 怎样经过前馈网络 |
| --- | --- |
| **第 0～2 层，共 3 层** | 普通 Dense FFN。`gate` 和 `up` 两条投影各做 `6144 → 12288`；SwiGLU 把两路逐元素结合成 `12288` 维，再经 `down_proj` 回到 `6144`。 |
| **第 3～77 层，共 75 层** | MoE。路由器从 `6144` 维输入算出 **256 个专家分数**，选中 **8 个路由专家**，另有 **1 个共享专家**。每个参与的专家内部走 `6144 → 2048 → 6144`，各路结果汇总后仍是 `[1,6144]`。 |

所以，经过一层之后，下一层接到的仍然是 **一个 6144 维的 token 表示**。变化的是这 6144 个数的内容：它们已经包含这一层从历史 token 读出的信息，以及前馈网络的变换结果。[vLLM 按层选择 Dense 或 MoE](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/models/deepseek_v32/nvidia/model.py#L91-L119) · [SwiGLU 实现](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/models/deepseek_v2.py#L244-L289)

## 五、走完 78 层：`6144 → 154880 → 下一个 token ID`

```text
最后一层输出      [1,6144]
最终 RMSNorm     [1,6144]
词表投影 lm_head [1,154880]   每个词表 token 得到一个 logit
采样             1 个 token ID
```

下一轮 decode，这个新 ID 再查 embedding，得到新的 `[1,6144]`；之前各层写好的 KV cache 继续使用。[vLLM 最终归一化](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/models/deepseek_v32/nvidia/model.py#L296-L322) · [词表投影与 logits](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/models/deepseek_v2.py#L1917-L1925)

把你最关心的**一层注意力**压缩成一行，就是：

```text
6144 维隐藏向量 → 2048 维 q_c → 每头 256 维 Q → 每头 576 维 Qabs
               → 每头 512 维注意力结果 → 每头 256 维 V → 展平 16384 → 回到 6144
```
