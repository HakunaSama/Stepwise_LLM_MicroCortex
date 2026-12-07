# DeepSeek MLA 的矩阵吸收 (Projection Absorption)版本的实现

由于本部分内容难度较高，我并没有足够的把握通过我的讲解让你对MLA具备很深刻的认识，所以在此指出一些参考资料，请读者在阅读不部分内容时要结合参考资料一起理解。参考来源：

DeepSeek-V2高性能推理优化笔记：MLA优化https://github.com/madsys-dev/deepseekv2-profile/blob/main/workspace/blog/optimizing-mla.md

如何看待 DeepSeek 发布的 MoE 大模型 DeepSeek-V2https://www.zhihu.com/question/655172528/answer/3492701118

DeepSeek模型解读:Scaling Law,MLA,MoEhttps://zhuanlan.zhihu.com/p/707492425

苏剑林 缓存与效果的极限拉扯：从MHA、MQA、GQA到MLA

前面我们从最直观的底层原理展示了MLA的计算过程，现在我们需要探索更多的细节，从代码和公式角度深入理解带有矩阵吸收版本的DeepSeekMLA的工程实现。

![image-20250617224912236](./assets/image-20250617224912236.png)

![deepseek-mla-矩阵吸收之迷-20250316140034131](./assets/deepseek-mla-矩阵吸收之迷-20250316140034131-1750153367097-3.webp)



## DeepSeek中的实现：

我们以DeepSeek中实际的参数再来回顾一下整个过程。

给定输入向量$h_t \in \mathbb{R}^{B \times L \times 5120}$，其中$B$为batch size，$L$为seq length，MLA的计算过程如下：

### **Q向量：**

首先将输入向量$h_t$低秩压缩到1536维的低维空间，得到Q压缩向量$c_t^Q$也就是代码中的q_lora_rank：
$$
c_t^Q = W^{DQ} h_t \in \mathbb{R}^{B \times L \times 1536}
$$
然后再将$c_t^Q$投影到$\mathbb{R}^{H \times 128}$的多头向量空间，其中H也=128是heads数，得到了Q向量的q_nope部分$q_t^C$：
$$
q_t^C = W^{UQ} c_t^Q \in \mathbb{R}^{B \times L \times H \times 128}
$$
再将$c_t^Q$投影到$\mathbb{R}^{H \times 64}$上并使用RoPE嵌入位置信息，得到Q向量的q_rope部分$q_t^R$：
$$
q_t^R = \mathrm{RoPE}(W^{QR} c_t^Q) \in \mathbb{R}^{B \times L \times H \times 64}
$$
将两部分拼接的到最终的Q向量$q_t$：
$$
q_t = [q_t^C, q_t^R] \in \mathbb{R}^{B \times L \times H \times 192}
$$

### KV向量:

首先将输入向量$h_t$低秩压缩到512维的低维空间，得到KV压缩向量$c_t^{KV}$也就是代码中的kv_lora_rank：
$$
c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{B \times L \times 512} 
$$
然后再将$c_t^{KV}$其投影到$\mathbb{R}^{H \times 128}$的多头向量空间，得到了K向量的k_npoe部分$k_t^C$：
$$
k_t^C = W^{UK} c_t^{KV} \in \mathbb{R}^{B \times L \times H \times 128}
$$
再将输入向量$h_t$投影到64维空间向量并使用RoPE嵌入位置信息，得到K向量的k_rpoe部分$k_t^R$
$$
k_t^R = \mathrm{RoPE}(W^{KR} h_t) \in \mathbb{R}^{B \times L \times 64}
$$
与Q不同的是，$k_t^R$维度是64而不是$\mathbb{R}^{H \times 64}$，完整的K是将K的k_rpoe部分广播到每个head后与k_npoe部分拼接得到：
$$
k_t = \begin{bmatrix} k_{t,1}^C & k_t^R \ k_{t,2}^C & k_t^R \ \vdots & \vdots \ \end{bmatrix} \in \mathbb{R}^{B \times L \times H \times 192}
$$
也就是说，每个head的k_rpoe部分是完全相同的。

至此我们有了：q_nope,q_rope,k_nope,k_rope,v，现在就可以进行位置编码和注意力计算了

### Attention计算：

传统的MHA并无差异，首先计算attention score：
$$
a = \mathrm{softmax}\left(\frac{q_t^\top k_t + \mathrm{Mask}}{\sqrt{192}}\right) = \mathrm{softmax}\left(\frac{{q_t^C}^\top k_t^C + {q_t^R}^\top k_t^R + \mathrm{Mask}}{\sqrt{128 + 64}} \right) \in \mathbb{R}^{B \times L \times H \times L}
$$
计算对V的加权和，并将所有head压平，得到Attention输出：
$$
 o = a \cdot v_t \in \mathbb{R}^{B \times L \times H \times 128} \cong \mathbb{R}^{B \times L \times 16384}
$$
经过另一个矩阵$W^O$的投影，就能得到MLA的最终输出：
$$
u = W^O o \in \mathbb{R}^{B \times L \times 5120} 
$$

### 代码分析：

```python
def forward(...):
    bsz, q_len, _ = hidden_states.size()
    
    # 计算Q：先降维再升维，好处是相比直接使用大小为 [5120, 24576] 的矩阵得到Q
    # [5120, 1536] * [1536, 24576] 这样的低秩分解（先得到q_lora_rank再得到q_nope和q_rope）在存储空间和计算量上都大幅度降低
    q = self.q_up_proj(self.q_down_layernorm(self.q_down_proj(hidden_states)))
    # 对q进行分组
    q = q.view(bsz, q_len, self.num_heads, self.q_head_dim).transpose(1, 2)
    
    # 切分 q_rope 和 q_nope 部分
    q_nope, q_rope = torch.split(
        q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
    )
    
    # 计算KV
    # 一个优化的 MLA KVCache 实现只需要缓存这个 compressed_kv 就行，不过后面实际上展开了
    compressed_kv = self.kv_dowm_proj_with_mqa(hidden_states)
    # 切分 c_kv 和 k_rope部分
    compressed_kv, k_rope = torch.split(
        compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
    )
    # k_rope：[b, seq_len, k_rope_head_dim]，重整维度用于后面广播
    k_rope = k_rope.view(bsz, q_len, 1, self.qk_rope_head_dim).transpose(1, 2)# [b, 1, seq_len, k_rope_head_dim]
    
    # 将 MLA 展开成标准 MHA 的形式
    kv = (
        #对c_kv进行norm，再升维
        self.kv_up_proj(self.kv_down_layernorm(compressed_kv))
        .view(bsz, q_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
        .transpose(1, 2)
        #进行head分组
        #[b, num_head, seq_len, ( k_nope_head_dim + v_head_dim )]
    )
    
    # 因为 kv_up_proj 打包了WUK矩阵和WUV矩阵
    # 切分 k_nope 和 v部分
    k_nope, value_states = torch.split(
        kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1
    )
    ...
    # 给需要 rope 的部分加 rope
    q_rope, k_rope = apply_rotary_pos_emb(q_rope, k_rope, cos, sin, position_ids)
    
    # 更新和拼接历史 KVCache，可以看到这里存储的是展开后的 MHA KVCache，也就是存储最后可以直接用于计算的K和V
    # 其中 q_head_dim 等于 qk_nope_head_dim + qk_rope_head_dim
    query_states = k_rope.new_empty(bsz, self.num_heads, q_len, self.q_head_dim)
    query_states[:, :, :, : self.qk_nope_head_dim] = q_nope
    query_states[:, :, :, self.qk_nope_head_dim :] = q_rope
    key_states = k_rope.new_empty(bsz, self.num_heads, q_len, self.q_head_dim)
    key_states[:, :, :, : self.qk_nope_head_dim] = k_nope
    key_states[:, :, :, self.qk_nope_head_dim :] = k_rope
    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos}  # Specific to RoPE models
        key_states, value_states = past_key_value.update(
            key_states, value_states, self.layer_idx, cache_kwargs
        )

    # 后续就是标准的 MHA 代码，不再赘述
    ...
```

### MLA模块的实现优化：

#### **KV Cache**：

在开源的版本中，存储的是完整的KV Cache，其实是违背了MLA减少KV Cache的本心的，我们尝试改为存储压缩后的$c_t^{KV}$，这里跟前面的理论部分一样，我们还要存储进行旋转位置编码之后的$k_t^R$

```python
# CacheCompressed
def forward(self, hidden_states_q: torch.Tensor, q_position_ids: torch.LongTensor, compressed_kv: torch.Tensor):
    ...
    kv_seq_len = compressed_kv.size(1)
    compressed_kv, k_rope = torch.split(
        compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
    )
    k_rope = k_rope.view(bsz, kv_seq_len, 1, self.qk_rope_head_dim).transpose(1, 2)
    #对c_kv进行norm，再升维
    kv = self.kv_up_proj(compressed_kv) \
        .view(bsz, kv_seq_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim) \
        .transpose(1, 2)
    #进行head分组
    #[b, num_head, seq_len, ( k_nope_head_dim + v_head_dim )]
    
    
    # 因为 kv_up_proj 打包了WUK矩阵和WUV矩阵
    # 切分 k_nope 和 v部分    
    k_nope, value_states = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
    ... 
```

注意两者入参的区别，明显compressed_kv小于完整的kv，因为compressed_kv是所有head共享的，缓存的内容从(batch, seq_len, num_head, nope_dim + rope_dim)变成了(batch, seq_len, compressed_dim)。

相比于缓存完整的KVCache，缓存压缩后的KVCache会带来较大的性能下降，因为要从compressed_dim 升维到完整的kv，当前的CacheCompressed实现实际上并不能缓解KVCache过大的问题，因为在计算MLA时，仍然需要存储解压后的完整的KVCache，还是可能引起OOM崩溃。

#### 矩阵吸收：

但是DeepSeekV2中提出可以将解压缩矩阵吸收到Q-projection和Out-projection中，从而可以在不解压缩KVCache的情况下直接计算出最终的Attention结果。

**对于K的吸收**：

在Attention Scores的计算公式中，非RoPE部分可以做展开
$$
attentionweight={q_t^C}^\top k_t^C \\
= (W^{UQ} c_t^Q)^{\top} W^{UK} c_t^{KV} \\
= {c_t^Q}^{\top}{W^{UQ}}^{\top} W^{UK} c_t^{KV} \\
= ({c_t^Q}^{\top}{W^{UQ}}^{\top} W^{UK}) c_t^{KV}
$$
即通过矩阵乘法结合律，可以改为计算：
$$
({c_t^Q}^{\top}{W^{UQ}}^{\top} W^{UK})
$$
这样就可以避免解压缩出完整的$k_t^C$

并且在原始版本的解压缩过程中，由于每个token的K都需要和$W^{UK}$相乘才能够得到，计算量较大，矩阵吸收后，$W^{UK}$只需要对$q_t^C$这一个向量相乘，也大大减少了浮点计算量。

**对于V的吸收**：
$$
finaloutput=A_{weight} (W^{UV} c^{KV}_t) W_O\\
=A_{weight} c^{KV}_t W^{UV} W^O\\
=A_{weight} c^{KV}_t (W^{UV} W^O)
$$
其中$W^{UV} W^O$可以像K吸收中的${W^{UQ}}^{\top} W^{UK}$一样被吸收。但是一般来说就是通过调整运算顺序来减少中间大矩阵的生成。

为了表达清楚，采用爱因斯坦求和约定（Einstein）来描述：

（爱因斯坦求和约定（Einstein）和einsum函数需要读者自行学习，有一点困难，但还请具有耐心，这个知识能够帮助你更好的理解矩阵、向量、张量的乘法。）

```python
#b: batch_size
#h: head_number 	头数
#d: value dim		v维度
#c: compressed_dim	压缩向量维度
#l: seq_len			序列长度
#q: seq_len
#D: output_dim/hidden_dim	最终输出向量维度

#W_UV 	[h,d,c] 对于每个头 h有一个d->c的变换矩阵
#c_t_KV	[b,l,c] 对于每个batch b的每一个token l，有一个c维度的c_t_KV
v_t = einsum('hdc,blc->blhd', W_UV, c_t_KV) # (1) v=W_UV * c_t_KV
#v_t	[b,l,h,d] 对于每个batch b的每一个token l，每一个head h，都有一个d维度的v_t

#a		[b,q,h,l] 对于每个batch b中的每一个q位置，在h头上，对于l位置的注意力分数
#v_t	[b,l,h,d] 对于每个batch b的每一个l位置，在h头上，都有一个d维度的v_t
#'bqhl,blhd->bqhd'两个l维度消除了，代表在l维度上求和了，q位置的v最后是所有l位置的v乘以分数求和的结果；
#b和h维度在两个输入中都有，输出中也有，代表既没有被求和，也没有被广播
o   = einsum('bqhl,blhd->bqhd', a, v_t)     # (2) o=a * v_t

u   = einsum('hdD,bhqd->bqD', W_o, o)       # (3) u=W_o * o

# 将上述三式合并，得到总的计算过程
u   = einsum('hdc,blc,bqhl,hdD->bqD', W_UV, c_t_KV, a, W_o) # W_UV * c_t_KV * a * W_o

# 利用结合律改变计算顺序
o_  = einsum('bhql,blc->bhqc', a, c_t_KV) # (4)  
# # 相对于 1 来说，中间变量更小，从 (b, l, h, d) 变成了(b, h, q, c)
o   = einsum('bhqc,hdc->bhqd', o_, W_UV)  # (5)
u   = einsum('hdD,bhqd->bqD', W_o, o)     # (6)
```

具体代码实现如下：

```python
# Absorbed_CacheCompressed
def forward(hidden_states_q: torch.Tensor, q_position_ids: torch.LongTensor, compressed_kv: torch.Tensor):
    ...
    kv_up_proj = self.kv_up_proj.weight.view(self.num_heads, -1, self.kv_lora_rank)
    # q_absorb [num_heads, k_nope_head_dim, kv_lora_rank]
    q_absorb = kv_up_proj[:, :self.q_nope_head_dim,:]
    # out_absorb [num_heads, v_head_dim, kv_lora_rank]
    out_absorb = kv_b_proj[:, self.q_nope_head_dim:, :]
    
    #获取旋转矩阵
    cos, sin = self.rotary_emb(q_rope)
    #对q_rope进行旋转位置编码，因为k_rope是直接从kvcache中取的，所以不用位置编码
    q_rope = apply_rotary_pos_emb(q_rope, cos, sin, q_position_ids)
    
    qk_head_dim = self.kv_lora_rank + self.qk_rope_head_dim
    query_states = k_rope.new_empty(bsz, self.num_heads, q_len, qk_head_dim)
    # 此处改变了q_nope的计算顺序
    # q_nope * WUK矩阵
    query_states[:, :, :, : self.kv_lora_rank] = torch.einsum('hdc,bhid->bhic', q_absorb, q_nope)
    query_states[:, :, :, self.kv_lora_rank :] = q_rope
    
    ...

    attn_weights = nn.functional.softmax(
        attn_weights, dim=-1, dtype=torch.float32
    ).to(q_nope.dtype)
    # 此处改变了attn_output的计算顺序
    # Aweight * compressed_kv
    attn_output = torch.einsum('bhql,blc->bhqc', attn_weights, compressed_kv)
    # Aweight * compressed_kv * WUV
    attn_output = torch.einsum('bhqc,hdc->bhqd', attn_output, out_absorb)

    if attn_output.size() != (bsz, self.num_heads, q_len, self.v_head_dim):
        raise ValueError(
            f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.v_head_dim)}, but is"
            f" {attn_output.size()}"
        )

    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.v_head_dim)
    attn_output = self.o_proj(attn_output)
```

#### Move Elision移动省略：

还记得我们之前说过在实际实现中，rope部分和nope部分不会拼接么，在原始代码中query_states和key_states会通过拼接RoPE和非RoPE部分得到：

```python
def forward(...):
    ...
    query_states = k_pe.new_empty(bsz, self.num_heads, q_len, self.q_head_dim)
    query_states[:, :, :, : self.qk_nope_head_dim] = q_nope
    query_states[:, :, :, self.qk_nope_head_dim :] = q_pe

    key_states = k_pe.new_empty(bsz, self.num_heads, kv_seq_len, self.q_head_dim)
    key_states[:, :, :, : self.qk_nope_head_dim] = k_nope
    key_states[:, :, :, self.qk_nope_head_dim :] = k_pe
    ...
```

这个过程会产生大量无用的数据拷贝和广播，会占据大量的显存空间导致OOM，可以采用Move Elision优化，即不再拼接rope和nope部分，而是直接分别计算rope和nope部分的attention score，然后相加
$$
q_t^\top k_t = {q_t^C}^\top k_t^C + {q_t^R}^\top k_t^R
$$
代码如下：

```python
# Absorbed_CacheCompressed_MoveElision
def forward(...):
    ...
    # qk_head_dim = self.kv_lora_rank + self.qk_rope_head_dim
    # query_states = k_pe.new_empty(bsz, self.num_heads, q_len, qk_head_dim)
    # query_states[:, :, :, : self.kv_lora_rank] = torch.einsum('hdc,bhid->bhic', q_absorb, q_nope)
    # query_states[:, :, :, self.kv_lora_rank :] = q_pe

    # key_states = k_pe.new_empty(bsz, self.num_heads, kv_seq_len, qk_head_dim)
    # key_states[:, :, :, : self.kv_lora_rank] = compressed_kv.unsqueeze(1)
    # key_states[:, :, :, self.kv_lora_rank :] = k_pe

    # attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.softmax_scale

    attn_weights = torch.matmul(q_pe, k_pe.transpose(2, 3)) + torch.einsum('bhqc,blc->bhql', q_nope, compressed_kv)
    attn_weights *= self.softmax_scale
    ...
```

#### Materializing Projection Matrices?

DeepSeek-v2中提出的$W^{UK}$被$W^{UQ}$吸收，$W^{UV}$被$W^{O}$吸收，但是其实并没有必要改变顺序，对模型参数进行预处理，将$W^{UK}$和$W^{UQ}$相乘以及$W^{UV}$和$W^{O}$相乘，因为$W^{UK}$与$W^{UQ}$相乘后的结果，可以视为$H$个大小为$1536 \times 512$的低秩（不超过128）矩阵，而$W^{UV}$与$W^O$相乘的结果可以视为$H$个大小为$5120 \times 512$的低秩矩阵。相比于用这些特别大的低秩矩阵做投影，明显不如按照低秩分解形式依次相乘来得划算。因此，我们认为这一步的优化并不是很有必要，所以在代码中，你会发现并没有很多吸收的步骤。