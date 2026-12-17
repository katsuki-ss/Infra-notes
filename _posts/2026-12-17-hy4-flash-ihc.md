---
layout: post
title: "Hy4 Flash 的 iHC 如何计算聚合权重 Pre 和分发权重 Post？"
---

Hy4 Flash 的 iHC 中，**聚合权重（Pre）和分发权重（Post）都是通过一个可学习的线性投影，根据当前 Token 的四条残差流动态计算得到的。**

这两组权重在进入 Attention 或 MoE 之前就已经同时计算完成。

下面结合 [Hy4 Flash 的实际源码](https://github.com/huggingface/transformers/blob/1690a1d3ae778f7e0dc81ee87ba13a9513c8dde9/src/transformers/models/hy_v4_flash/modeling_hy_v4_flash.py#L928-L967) 逐行解释。

## 一、整体计算流程

```text
                 hidden_streams
                  [B,S,4,3072]
                         │
                      flatten
                         │
                   [B,S,12288]
                         │
              ┌──────────┴──────────┐
              ▼                     ▼
        Linear(12288,8)        Inverse RMS
           [B,S,8]               [B,S,1]
              │                     │
              └──────────×──────────┘
                         │
                     [B,S,8]
                         │
                    split(4,4)
                ┌────────┴────────┐
                ▼                 ▼
           pre_logits        post_logits
             [B,S,4]           [B,S,4]
                │                 │
          × pre_scale       × post_scale
          + pre_bias        + post_bias
                │                 │
             Sigmoid           Sigmoid
                │                 │
                │                × 2
                ▼                 ▼
               pre               post
             [B,S,4]           [B,S,4]
                │                 │
             聚合权重           分发权重
```

## 二、有哪些可学习参数？

首先看 `HYV4FlashHyperConnection` 的初始化代码。

```python
self.hc_mult = config.hc_mult
self.hc_eps = config.hc_eps

self.input_norm = HYV4FlashUnweightedRMSNorm(
    eps=config.rms_norm_eps
)

concatenated_weights_size = 2 * self.hc_mult

self.fn = nn.Parameter(
    torch.empty(
        concatenated_weights_size,
        self.hc_mult * config.hidden_size,
        dtype=torch.float32
    )
)

self.base = nn.Parameter(
    torch.empty(concatenated_weights_size, dtype=torch.float32)
)

self.scale = nn.Parameter(
    torch.empty(2, dtype=torch.float32)
)

self.hc_post_magnitude = config.hc_magnitude
```

Hy4 Flash 的实际配置为：

```python
hc_mult = 4
hidden_size = 3072
hc_eps = 1e-6
hc_magnitude = 2.0
rms_norm_eps = 1e-5
```

因此：

```python
concatenated_weights_size = 2 * 4 = 8
```

共有三组可学习参数。

| 参数 | 维度 | 含义 |
|---|---|---|
| `self.fn` | `[8,12288]` | 权重生成矩阵 |
| `self.base` | `[8]` | 8 个偏置参数 |
| `self.scale` | `[2]` | Pre 和 Post 各自的缩放系数 |

其中：

```text
self.fn [8,12288]

┌───────────────────────────┐
│ W_pre_0                   │
│ W_pre_1                   │  前4行生成聚合权重
│ W_pre_2                   │
│ W_pre_3                   │
├───────────────────────────┤
│ W_post_0                  │
│ W_post_1                  │  后4行生成分发权重
│ W_post_2                  │
│ W_post_3                  │
└───────────────────────────┘
```

每一行都有 12288 个参数，因此每个权重都可以利用全部四条残差流的信息。

单个 iHC 模块的可学习参数量为：

<div style="max-width:100%;overflow-x:auto;padding:.6em 0"><div style="width:max-content;min-width:100%"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mn>8</mn><mo>×</mo><mn>12288</mn><mo>+</mo><mn>8</mn><mo>+</mo><mn>2</mn><mo>=</mo><menclose notation="box"><mstyle scriptlevel="0" displaystyle="false"><mstyle scriptlevel="0" displaystyle="false"><mstyle scriptlevel="0" displaystyle="true"><mn>98314</mn></mstyle></mstyle></mstyle></menclose></mrow><annotation encoding="application/x-tex">8\times12288+8+2=\boxed{98314}</annotation></semantics></math></div></div>

## 三、逐行解释权重生成过程

### 1. 将四条残差流展平

```python
flat = hidden_streams.flatten(2).float()
```

假设输入为：

```python
hidden_streams.shape = [B, S, 4, 3072]
```

执行 `flatten(2)`：

```text
[B,S,4,3072]
      ↓
[B,S,12288]
```

相当于将四条残差流拼接起来：

```text
┌──────────┬──────────┬──────────┬──────────┐
│ Stream 0 │ Stream 1 │ Stream 2 │ Stream 3 │
│   3072   │   3072   │   3072   │   3072   │
└──────────┴──────────┴──────────┴──────────┘
                    12288
```

数学表达为：

<div style="max-width:100%;overflow-x:auto;padding:.6em 0"><div style="width:max-content;min-width:100%"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>x</mi><mo>=</mo><mo stretchy="false">[</mo><msub><mi>X</mi><mn>0</mn></msub><mo separator="true">;</mo><msub><mi>X</mi><mn>1</mn></msub><mo separator="true">;</mo><msub><mi>X</mi><mn>2</mn></msub><mo separator="true">;</mo><msub><mi>X</mi><mn>3</mn></msub><mo stretchy="false">]</mo><mo>∈</mo><msup><mi mathvariant="double-struck">R</mi><mn>12288</mn></msup></mrow><annotation encoding="application/x-tex">x=[X_0;X_1;X_2;X_3]\in\mathbb R^{12288}</annotation></semantics></math></div></div>

`.float()` 会将张量转换成 FP32，提高权重计算的数值稳定性。

---

### 2. 线性投影并进行 RMS 归一化

```python
mixes = F.linear(
    flat, self.fn.float()
) * self.input_norm(flat)
```

这行分为三个步骤。

#### 2.1 线性投影

```python
F.linear(flat, self.fn.float())
```

相当于：

```python
flat @ self.fn.T
```

维度变化：

```text
[B,S,12288] @ [12288,8]
             ↓
          [B,S,8]
```

此时每个 Token 得到 8 个数值：

```text
[z0, z1, z2, z3, z4, z5, z6, z7]
```

#### 2.2 计算 RMS 的倒数

这里的 `self.input_norm` 比较特殊，源码为：

```python
def forward(self, x):
    return torch.rsqrt(
        x.float().square().mean(-1, keepdim=True)
        + self.variance_epsilon
    ).to(x.dtype)
```

其数学表达为：

<div style="max-width:100%;overflow-x:auto;padding:.6em 0"><div style="width:max-content;min-width:100%"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>r</mi><mo>=</mo><mfrac><mn>1</mn><msqrt><mrow><mfrac><mn>1</mn><mn>12288</mn></mfrac><munderover><mo>∑</mo><mrow><mi>j</mi><mo>=</mo><mn>1</mn></mrow><mn>12288</mn></munderover><msubsup><mi>x</mi><mi>j</mi><mn>2</mn></msubsup><mo>+</mo><msup><mn>10</mn><mrow><mo>−</mo><mn>5</mn></mrow></msup></mrow></msqrt></mfrac></mrow><annotation encoding="application/x-tex">r=\frac{1}{ \sqrt{\frac{1}{12288}\sum_{j=1}^{12288}x_j^2+10^{-5}} }</annotation></semantics></math></div></div>

维度变化：

```text
[B,S,12288]
     ↓ square
[B,S,12288]
     ↓ mean
[B,S,1]
     ↓ rsqrt
[B,S,1]
```

这里仅返回 RMS 的倒数。

#### 2.3 相乘

```python
mixes = F.linear(flat, self.fn.float()) * self.input_norm(flat)
```

利用广播机制：

```text
[B,S,8]
   ×
[B,S,1]
   ↓
[B,S,8]
```

整体数学公式为：

<div style="max-width:100%;overflow-x:auto;padding:.6em 0"><div style="width:max-content;min-width:100%"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><menclose notation="box"><mstyle scriptlevel="0" displaystyle="false"><mstyle scriptlevel="0" displaystyle="false"><mstyle scriptlevel="0" displaystyle="true"><mrow><mi>z</mi><mo>=</mo><mfrac><mrow><mi>W</mi><mi>x</mi></mrow><msqrt><mrow><mi mathvariant="normal">mean</mi><mo>⁡</mo><mo stretchy="false">(</mo><msup><mi>x</mi><mn>2</mn></msup><mo stretchy="false">)</mo><mo>+</mo><msup><mn>10</mn><mrow><mo>−</mo><mn>5</mn></mrow></msup></mrow></msqrt></mfrac></mrow></mstyle></mstyle></mstyle></menclose></mrow><annotation encoding="application/x-tex">\boxed{ z=\frac{Wx}{\sqrt{\operatorname{mean}(x^2)+10^{-5}}} }</annotation></semantics></math></div></div>

其中：

<div style="max-width:100%;overflow-x:auto;padding:.6em 0"><div style="width:max-content;min-width:100%"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>W</mi><mo>∈</mo><msup><mi mathvariant="double-struck">R</mi><mrow><mn>8</mn><mo>×</mo><mn>12288</mn></mrow></msup></mrow><annotation encoding="application/x-tex">W\in\mathbb R^{8\times12288}</annotation></semantics></math></div></div>

<div style="max-width:100%;overflow-x:auto;padding:.6em 0"><div style="width:max-content;min-width:100%"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>z</mi><mo>∈</mo><msup><mi mathvariant="double-struck">R</mi><mn>8</mn></msup></mrow><annotation encoding="application/x-tex">z\in\mathbb R^8</annotation></semantics></math></div></div>

这样可以减小输入残差流整体数值大小对权重生成的影响。

---

### 3. 拆分偏置参数

```python
pre_b, post_b = self.base.split(
    self.hc_mult, dim=-1
)
```

当前：

```python
self.base.shape = [8]
```

拆分为：

```python
pre_b.shape  = [4]
post_b.shape = [4]
```

即：

```text
self.base
[b0,b1,b2,b3,b4,b5,b6,b7]
 └─────┬────┘ └────┬─────┘
     pre_b       post_b
```

这两组偏置参数都是通过模型训练学习得到的。

---

### 4. 拆分缩放系数

```python
pre_scale, post_scale = self.scale.unbind(0)
```

当前：

```python
self.scale.shape = [2]
```

拆分为两个标量：

```python
pre_scale    # 聚合权重缩放系数
post_scale   # 分发权重缩放系数
```

注意，四个 Pre 权重共享一个 `pre_scale`，四个 Post 权重共享一个 `post_scale`。

---

### 5. 拆分投影结果

```python
pre_logits, post_logits = mixes.split(
    self.hc_mult, dim=-1
)
```

维度变化：

```text
                mixes
               [B,S,8]
                  │
              split(4,4)
          ┌───────┴───────┐
          ▼               ▼
     pre_logits       post_logits
       [B,S,4]          [B,S,4]
```

即：

```python
pre_logits = mixes[..., :4]
post_logits = mixes[..., 4:]
```

---

### 6. 生成聚合权重 Pre

```python
pre = torch.sigmoid(
    pre_logits * pre_scale + pre_b
) + self.hc_eps
```

数学公式：

<div style="max-width:100%;overflow-x:auto;padding:.6em 0"><div style="width:max-content;min-width:100%"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><menclose notation="box"><mstyle scriptlevel="0" displaystyle="false"><mstyle scriptlevel="0" displaystyle="false"><mstyle scriptlevel="0" displaystyle="true"><mrow><msub><mi>a</mi><mi>i</mi></msub><mo>=</mo><mi>σ</mi><mo stretchy="false">(</mo><msub><mi>s</mi><mrow><mi>p</mi><mi>r</mi><mi>e</mi></mrow></msub><msub><mi>z</mi><mi>i</mi></msub><mo>+</mo><msubsup><mi>b</mi><mi>i</mi><mrow><mi>p</mi><mi>r</mi><mi>e</mi></mrow></msubsup><mo stretchy="false">)</mo><mo>+</mo><mi>ϵ</mi></mrow></mstyle></mstyle></mstyle></menclose></mrow><annotation encoding="application/x-tex">\boxed{ a_i=\sigma(s_{pre}z_i+b_i^{pre})+\epsilon }</annotation></semantics></math></div></div>

其中：

- <math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>z</mi><mi>i</mi></msub></mrow><annotation encoding="application/x-tex">z_i</annotation></semantics></math> 为动态计算的投影结果。
- <math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>s</mi><mrow><mi>p</mi><mi>r</mi><mi>e</mi></mrow></msub></mrow><annotation encoding="application/x-tex">s_{pre}</annotation></semantics></math> 为可学习的缩放系数。
- <math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msubsup><mi>b</mi><mi>i</mi><mrow><mi>p</mi><mi>r</mi><mi>e</mi></mrow></msubsup></mrow><annotation encoding="application/x-tex">b_i^{pre}</annotation></semantics></math> 为可学习的偏置。
- <math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>ϵ</mi><mo>=</mo><msup><mn>10</mn><mrow><mo>−</mo><mn>6</mn></mrow></msup></mrow><annotation encoding="application/x-tex">\epsilon=10^{-6}</annotation></semantics></math>。

维度变化：

```text
pre_logits     [B,S,4]
pre_scale      scalar
pre_b          [4]
                 ↓
pre            [B,S,4]
```

假设某个 Token 计算得到：

```python
pre = [0.1, 0.4, 0.2, 0.5]
```

那么聚合结果为：

<div style="max-width:100%;overflow-x:auto;padding:.6em 0"><div style="width:max-content;min-width:100%"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>X</mi><mrow><mi>i</mi><mi>n</mi></mrow></msub><mo>=</mo><mn>0.1</mn><msub><mi>X</mi><mn>0</mn></msub><mo>+</mo><mn>0.4</mn><msub><mi>X</mi><mn>1</mn></msub><mo>+</mo><mn>0.2</mn><msub><mi>X</mi><mn>2</mn></msub><mo>+</mo><mn>0.5</mn><msub><mi>X</mi><mn>3</mn></msub></mrow><annotation encoding="application/x-tex">X_{in}=0.1X_0+0.4X_1+0.2X_2+0.5X_3</annotation></semantics></math></div></div>

**注意这里使用的是 Sigmoid，四个权重之和不要求等于 1。**

---

### 7. 生成分发权重 Post

```python
post = self.hc_post_magnitude * torch.sigmoid(
    post_logits * post_scale + post_b
) + self.hc_eps
```

Hy4 Flash 中：

```python
self.hc_post_magnitude = 2.0
```

因此：

```python
post = 2.0 * torch.sigmoid(
    post_logits * post_scale + post_b
) + 1e-6
```

数学公式：

<div style="max-width:100%;overflow-x:auto;padding:.6em 0"><div style="width:max-content;min-width:100%"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><menclose notation="box"><mstyle scriptlevel="0" displaystyle="false"><mstyle scriptlevel="0" displaystyle="false"><mstyle scriptlevel="0" displaystyle="true"><mrow><msub><mi>c</mi><mi>i</mi></msub><mo>=</mo><mn>2</mn><mi>σ</mi><mo stretchy="false">(</mo><msub><mi>s</mi><mrow><mi>p</mi><mi>o</mi><mi>s</mi><mi>t</mi></mrow></msub><msub><mi>z</mi><mrow><mi>i</mi><mo>+</mo><mn>4</mn></mrow></msub><mo>+</mo><msubsup><mi>b</mi><mi>i</mi><mrow><mi>p</mi><mi>o</mi><mi>s</mi><mi>t</mi></mrow></msubsup><mo stretchy="false">)</mo><mo>+</mo><mi>ϵ</mi></mrow></mstyle></mstyle></mstyle></menclose></mrow><annotation encoding="application/x-tex">\boxed{ c_i=2\sigma(s_{post}z_{i+4}+b_i^{post})+\epsilon }</annotation></semantics></math></div></div>

最终：

```python
post.shape = [B, S, 4]
```

Pre 和 Post 的区别为：

| | Pre | Post |
|---|---|---|
| 激活函数 | Sigmoid | 2 × Sigmoid |
| 权重范围（忽略 ε） | (0,1) | (0,2) |
| 作用 | 聚合四条残差流 | 分发模块输出 |
| 权重和是否为 1 | 不要求 | 不要求 |
| 是否动态计算 | 是 | 是 |

Post 可以大于 1，因此允许某条残差流更强地接收当前 Attention 或 MoE 的输出。

---

### 8. 使用 Pre 聚合四条残差流

```python
out = torch.sum(
    pre.unsqueeze(-1) * hidden_streams,
    dim=2
)
```

首先：

```python
pre.unsqueeze(-1)
```

```text
[B,S,4] → [B,S,4,1]
```

然后相乘：

```text
       [B,S,4,1]
   ×   [B,S,4,3072]
   ─────────────────
       [B,S,4,3072]
```

最后沿残差流维度求和：

```text
[B,S,4,3072]
      ↓ sum(dim=2)
[B,S,3072]
```

数学公式：

<div style="max-width:100%;overflow-x:auto;padding:.6em 0"><div style="width:max-content;min-width:100%"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>X</mi><mrow><mi>i</mi><mi>n</mi></mrow></msub><mo>=</mo><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>0</mn></mrow><mn>3</mn></munderover><msub><mi>a</mi><mi>i</mi></msub><msub><mi>X</mi><mi>i</mi></msub></mrow><annotation encoding="application/x-tex">X_{in}=\sum_{i=0}^{3}a_iX_i</annotation></semantics></math></div></div>

最终返回：

```python
return post, out.to(hidden_streams.dtype)
```

```python
post.shape = [B,S,4]
out.shape  = [B,S,3072]
```

## 四、举一个完整的数值例子

为了方便理解，假设每条残差流只有 2 维。

```python
X0 = [1, 2]
X1 = [3, 4]
X2 = [5, 6]
X3 = [7, 8]
```

经过前面的权重生成网络，假设得到：

```python
pre  = [0.1, 0.2, 0.3, 0.4]
post = [0.5, 1.0, 1.5, 0.8]
```

### 第一步：聚合

```python
X_in = (
    0.1 * X0
  + 0.2 * X1
  + 0.3 * X2
  + 0.4 * X3
)
```

得到：

```python
X_in = [5, 6]
```

### 第二步：执行 Attention

假设 Attention 及其前后归一化计算得到：

```python
Y = [2, 4]
```

### 第三步：分发并更新残差

```python
X0_new = X0 + 0.5 * Y
X1_new = X1 + 1.0 * Y
X2_new = X2 + 1.5 * Y
X3_new = X3 + 0.8 * Y
```

结果为：

| 残差流 | 原始值 | Post 权重 | 更新后 |
|---|---|---:|---|
| Stream 0 | `[1,2]` | 0.5 | `[2,4]` |
| Stream 1 | `[3,4]` | 1.0 | `[5,8]` |
| Stream 2 | `[5,6]` | 1.5 | `[8,12]` |
| Stream 3 | `[7,8]` | 0.8 | `[8.6,11.2]` |

## 五、这些权重最开始是怎么初始化的？

Hy4 Flash 的[初始化源码](https://github.com/huggingface/transformers/blob/1690a1d3ae778f7e0dc81ee87ba13a9513c8dde9/src/transformers/models/hy_v4_flash/modeling_hy_v4_flash.py#L1111-L1118)也很有意思：

```python
init.normal_(module.fn, mean=0.0, std=0.006)

init.constant_(module.scale, 0.01)

base_value = -math.log(3)

base = torch.zeros_like(module.base)

base[:4] = base_value

init.copy_(module.base, base)
```

所以初始化时：

```python
pre_scale  = 0.01
post_scale = 0.01

pre_b  = [-ln(3), -ln(3), -ln(3), -ln(3)]
post_b = [0, 0, 0, 0]
```

由于初始缩放系数很小，忽略动态投影项和 ε，可得：

### Pre 初始化

<div style="max-width:100%;overflow-x:auto;padding:.6em 0"><div style="width:max-content;min-width:100%"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>σ</mi><mo stretchy="false">(</mo><mo>−</mo><mi>ln</mi><mo>⁡</mo><mn>3</mn><mo stretchy="false">)</mo><mo>=</mo><mfrac><mn>1</mn><mrow><mn>1</mn><mo>+</mo><mn>3</mn></mrow></mfrac><mo>=</mo><mn>0.25</mn></mrow><annotation encoding="application/x-tex">\sigma(-\ln3)=\frac{1}{1+3}=0.25</annotation></semantics></math></div></div>

因此：

```python
pre ≈ [0.25, 0.25, 0.25, 0.25]
```

### Post 初始化

<div style="max-width:100%;overflow-x:auto;padding:.6em 0"><div style="width:max-content;min-width:100%"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mn>2</mn><mi>σ</mi><mo stretchy="false">(</mo><mn>0</mn><mo stretchy="false">)</mo><mo>=</mo><mn>2</mn><mo>×</mo><mn>0.5</mn><mo>=</mo><mn>1</mn></mrow><annotation encoding="application/x-tex">2\sigma(0)=2\times0.5=1</annotation></semantics></math></div></div>

因此：

```python
post ≈ [1, 1, 1, 1]
```

这意味着模型在初始化时近似执行：

<div style="max-width:100%;overflow-x:auto;padding:.6em 0"><div style="width:max-content;min-width:100%"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>X</mi><mrow><mi>i</mi><mi>n</mi></mrow></msub><mo>=</mo><mfrac><mrow><msub><mi>X</mi><mn>0</mn></msub><mo>+</mo><msub><mi>X</mi><mn>1</mn></msub><mo>+</mo><msub><mi>X</mi><mn>2</mn></msub><mo>+</mo><msub><mi>X</mi><mn>3</mn></msub></mrow><mn>4</mn></mfrac></mrow><annotation encoding="application/x-tex">X_{in}=\frac{X_0+X_1+X_2+X_3}{4}</annotation></semantics></math></div></div>

<div style="max-width:100%;overflow-x:auto;padding:.6em 0"><div style="width:max-content;min-width:100%"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msubsup><mi>X</mi><mi>i</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msubsup><mo>=</mo><msub><mi>X</mi><mi>i</mi></msub><mo>+</mo><mi>F</mi><mo stretchy="false">(</mo><msub><mi>X</mi><mrow><mi>i</mi><mi>n</mi></mrow></msub><mo stretchy="false">)</mo></mrow><annotation encoding="application/x-tex">X&#x27;_i=X_i+F(X_{in})</annotation></semantics></math></div></div>

随着训练进行，模型通过反向传播更新 `fn`、`base` 和 `scale`，逐渐学习如何根据不同 Token 动态聚合和分发信息。

---

## 六、总结

整个 iHC 的计算可以用以下几行伪代码概括：

```python
# X: [B,S,4,3072]

# 1. 展平
x = X.flatten(2)                        # [B,S,12288]

# 2. 生成动态权重
z = linear(x) / rms(x)                  # [B,S,8]

# 3. 聚合权重
pre = sigmoid(z[..., :4] * s1 + b1)     # [B,S,4]

# 4. 分发权重
post = 2 * sigmoid(z[..., 4:] * s2 + b2) # [B,S,4]

# 5. 聚合
x_in = (pre.unsqueeze(-1) * X).sum(2)   # [B,S,3072]

# 6. 执行 Attention 或 MoE（含归一化）
y = F(x_in)                             # [B,S,3072]

# 7. 分发并更新残差
X_new = X + post.unsqueeze(-1) * y.unsqueeze(2)
                                        # [B,S,4,3072]
```

**最关键的一点是区分模型参数和动态权重。** `fn`、`base`、`scale` 是训练学习得到的模型参数，而 `pre`、`post` 是利用这些模型参数，根据当前 Token 的四条残差流实时计算出来的动态权重。不同 Token、不同层、不同 Attention 和 MoE 子模块，都可以产生不同的聚合和分发权重。
