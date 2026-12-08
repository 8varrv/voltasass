# Qwen4-35B-A3B text decoder on V100

The 40-layer decoder occupies **20,209,291,776 bytes (18.8214 GiB)** of packed GPU weights with the lexical table on the host and the optional draft layer omitted. A single-token decode activates **3,090,963,072 packed weight bytes** under the one-read accounting convention below. At the requested 850 GB/s, the corresponding weights-only roof is **275.0 tokens/s**. Neither figure includes KV cache or execution buffers.

## Checkpoint identity and inventory

Qwen names the multimodal wrapper `qwen4_moe` and its text config `qwen4_moe_text`. The GGUF architecture key is **qwen4exp**. PR 33626 registers this released model on the existing graph. The requested IQ4_XS file is the language decoder with its draft weights. Vision encoder/projector weights reside separately. The official config declares 40 text layers and one MTP layer, consistent with GGUF block_count 41. [Qwen config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/config.json) · [llama.cpp PR 33626](https://github.com/ggml-org/llama.cpp/pull/33626)

I read the binary GGUF v3 header by HTTP Range from the pinned Bartowski revision. It contains 66 metadata entries and 912 tensor descriptors. The data region begins at byte 11,006,752. The SHA-256 of bytes 0 through 11,006,751 inclusive is `6a79ca92b7da3b238819277381305b25967097917e28637b2c21209872ad8485`. Shapes and types below come from those descriptors. The computed payload ends exactly at the server-reported file length of 32,227,348,768 bytes. The recipe's value of 32,216,342,016 bytes matches the sum of tensor payloads. [GGUF binary](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/beca70cfdea28322e3ed11e224848936fb0ccfc6/Qwen4-35B-A3B-IQ4_XS.gguf) · [Quantization recipe](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/blob/beca70cfdea28322e3ed11e224848936fb0ccfc6/layouts/Qwen4-35B-A3B-IQ4_XS.layout.json)

Global rows give full names. For every other row prepend `blk.i.`. **All** expands over i = 0…39, **GDN** over those i with i mod 4 ∈ {0,1,2}, **QSA** over i = 3,7,…,39, **PLE** over i = 1, and **MTP** over i = 40. Dimensions are in GGML order, fastest axis first. For a projection [I,O], output o is the dot product of input x with stored row o. Expert e is a contiguous slice on the last axis of [I,O,E]. Vector axes of length 8192 flatten four consecutive streams of width 2048. Bytes include quantizer block scales and codes.

| Scope | Name or suffix | GGML dimensions | Type | Count | Bytes each |
|---|---|---|---|---:|---:|
| All | `ffn_down_exps.weight` | 512 × 2048 × 256 | IQ4_XS | 40 | 142,606,336 |
| All | `ffn_down_shexp.weight` | 512 × 2048 | Q8_0 | 40 | 1,114,112 |
| All | `ffn_gate_exps.weight` | 2048 × 512 × 256 | IQ4_XS | 40 | 142,606,336 |
| All | `ffn_gate_inp_shexp.weight` | 2048 | F32 | 40 | 8,192 |
| All | `ffn_gate_inp.weight` | 2048 × 256 | F32 | 40 | 2,097,152 |
| All | `ffn_gate_shexp.weight` | 2048 × 512 | Q8_0 | 40 | 1,114,112 |
| All | `ffn_up_exps.weight` | 2048 × 512 × 256 | IQ4_XS | 40 | 142,606,336 |
| All | `ffn_up_shexp.weight` | 2048 × 512 | Q8_0 | 40 | 1,114,112 |
| All | `hc_attn_down_inject.weight` | 8192 × 260 | Q8_0 | 40 | 2,263,040 |
| All | `hc_attn_norm.weight` | 8192 | F32 | 40 | 32,768 |
| All | `hc_attn_up.weight` | 256 × 8192 | Q8_0 | 40 | 2,228,224 |
| All | `hc_ffn_down_inject.weight` | 8192 × 260 | Q8_0 | 40 | 2,263,040 |
| All | `hc_ffn_norm.weight` | 8192 | F32 | 40 | 32,768 |
| All | `hc_ffn_up.weight` | 256 × 8192 | Q8_0 | 40 | 2,228,224 |
| GDN | `attn_qkv_gate.weight` | 2048 × 12288 | Q8_0 | 30 | 26,738,688 |
| GDN | `ssm_a` | 32 | F32 | 30 | 128 |
| GDN | `ssm_beta_alpha.weight` | 2048 × 64 | F32 | 30 | 524,288 |
| GDN | `ssm_conv1d.weight` | 4 × 8192 | F32 | 30 | 131,072 |
| GDN | `ssm_dt.bias` | 32 | F32 | 30 | 128 |
| GDN | `ssm_norm.weight` | 128 | F32 | 30 | 512 |
| GDN | `ssm_out.weight` | 4096 × 2048 | Q8_0 | 30 | 8,912,896 |
| Global | `output_hc_down.weight` | 8192 × 256 | BF16 | 1 | 4,194,304 |
| Global | `output_hc_norm.weight` | 8192 | F32 | 1 | 32,768 |
| Global | `output_hc_up.weight` | 256 × 8192 | BF16 | 1 | 4,194,304 |
| Global | `output.weight` | 2048 × 248320 | Q8_0 | 1 | 540,344,320 |
| Global | `per_layer_token_embd.weight` | 128 × 160003584 | IQ4_NL | 1 | 11,520,258,048 |
| Global | `token_embd.weight` | 2048 × 248320 | Q8_0 | 1 | 540,344,320 |
| MTP | `attn_k_norm.weight` | 256 | F32 | 1 | 1,024 |
| MTP | `attn_k.weight` | 2048 × 512 | Q4_0 | 1 | 589,824 |
| MTP | `attn_output.weight` | 4096 × 2048 | Q4_0 | 1 | 4,718,592 |
| MTP | `attn_q_norm.weight` | 256 | F32 | 1 | 1,024 |
| MTP | `attn_q.weight` | 2048 × 8192 | Q4_0 | 1 | 9,437,184 |
| MTP | `attn_v.weight` | 2048 × 512 | Q4_0 | 1 | 589,824 |
| MTP | `ffn_down_exps.weight` | 512 × 2048 × 256 | Q4_0 | 1 | 150,994,944 |
| MTP | `ffn_down_shexp.weight` | 512 × 2048 | Q4_0 | 1 | 589,824 |
| MTP | `ffn_gate_exps.weight` | 2048 × 512 × 256 | Q4_0 | 1 | 150,994,944 |
| MTP | `ffn_gate_inp_shexp.weight` | 2048 | F32 | 1 | 8,192 |
| MTP | `ffn_gate_inp.weight` | 2048 × 256 | F32 | 1 | 2,097,152 |
| MTP | `ffn_gate_shexp.weight` | 2048 × 512 | Q4_0 | 1 | 589,824 |
| MTP | `ffn_up_exps.weight` | 2048 × 512 × 256 | Q4_0 | 1 | 150,994,944 |
| MTP | `ffn_up_shexp.weight` | 2048 × 512 | Q4_0 | 1 | 589,824 |
| MTP | `hc_attn_down_inject.weight` | 8192 × 260 | Q4_0 | 1 | 1,198,080 |
| MTP | `hc_attn_norm.weight` | 8192 | F32 | 1 | 32,768 |
| MTP | `hc_attn_up.weight` | 256 × 8192 | Q4_0 | 1 | 1,179,648 |
| MTP | `hc_ffn_down_inject.weight` | 8192 × 260 | Q4_0 | 1 | 1,198,080 |
| MTP | `hc_ffn_norm.weight` | 8192 | F32 | 1 | 32,768 |
| MTP | `hc_ffn_up.weight` | 256 × 8192 | Q4_0 | 1 | 1,179,648 |
| MTP | `indexer.k_norm.weight` | 128 | F32 | 1 | 512 |
| MTP | `indexer.k_proj.weight` | 2048 × 128 | BF16 | 1 | 524,288 |
| MTP | `indexer.q_norm.weight` | 128 | F32 | 1 | 512 |
| MTP | `indexer.q_proj.weight` | 2048 × 512 | BF16 | 1 | 2,097,152 |
| MTP | `nextn.eh_proj.weight` | 4096 × 2048 | Q4_0 | 1 | 4,718,592 |
| MTP | `nextn.enorm.weight` | 2048 | F32 | 1 | 8,192 |
| MTP | `nextn.hc_head_down.weight` | 8192 × 256 | Q4_0 | 1 | 1,179,648 |
| MTP | `nextn.hc_head_norm.weight` | 8192 | F32 | 1 | 32,768 |
| MTP | `nextn.hc_head_up.weight` | 256 × 8192 | Q4_0 | 1 | 1,179,648 |
| MTP | `nextn.hnorm.weight` | 8192 | F32 | 1 | 32,768 |
| PLE | `ple_conv1d.weight` | 4 × 8192 | F16 | 1 | 65,536 |
| PLE | `ple_key.weight` | 2048 × 8192 | Q8_0 | 1 | 17,825,792 |
| PLE | `ple_norm_conv.weight` | 8192 | F32 | 1 | 32,768 |
| PLE | `ple_norm_key.weight` | 8192 | F32 | 1 | 32,768 |
| PLE | `ple_norm_query.weight` | 8192 | F32 | 1 | 32,768 |
| PLE | `ple_value.weight` | 2048 × 2048 | Q8_0 | 1 | 4,456,448 |
| QSA | `attn_k_norm.weight` | 256 | F32 | 10 | 1,024 |
| QSA | `attn_k.weight` | 2048 × 512 | Q8_0 | 10 | 1,114,112 |
| QSA | `attn_output.weight` | 4096 × 2048 | Q8_0 | 10 | 8,912,896 |
| QSA | `attn_q_norm.weight` | 256 | F32 | 10 | 1,024 |
| QSA | `attn_q.weight` | 2048 × 8192 | Q8_0 | 10 | 17,825,792 |
| QSA | `attn_v.weight` | 2048 × 512 | Q8_0 | 10 | 1,114,112 |
| QSA | `indexer.k_norm.weight` | 128 | F32 | 10 | 512 |
| QSA | `indexer.k_proj.weight` | 2048 × 128 | BF16 | 10 | 524,288 |
| QSA | `indexer.q_norm.weight` | 128 | F32 | 10 | 512 |
| QSA | `indexer.q_proj.weight` | 2048 × 512 | BF16 | 10 | 2,097,152 |

## Forward contract

The equations describe inference for each valid text token in one sequence. All histories are sequence-private and start empty/zero. Use float32 reductions for normalization, router softmax and the reference delta recurrence. Mathematical equivalence allows normal floating-point and quantization differences between kernels. Define R(x,w) = w ⊙ x / sqrt(mean(x²) + 10⁻⁶) over the stated feature axis, and SiLU(x) = x sigmoid(x). Stored GGUF gammas multiply directly. In HF the ordinary RMSNorm parameter is zero-centered (effective gamma = 1 + parameter), while gated GDN RMSNorm has a direct gamma. Adding one again to GGUF norms changes the model. [HF arithmetic](https://github.com/huggingface/transformers/blob/4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L76-L121) · [Converter](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/conversion/qwen4exp.py)

### Stream initialization, sublayer reads and writes, and logits

For input id u set X[s,:] = token_embd[u,:] for each s ∈ {0,1,2,3}. In block 1 apply PLE to X first. In each block perform the following operation twice, first with the attention HC weights and GDN/QSA, then with the FFN HC weights and MoE, taking the updated X as the second input.

1. Set N[s] = R(X[s], norm[s]) separately over each 2048-vector. Let n = concat(N[0],…,N[3]).
2. Compute p = down_inject(n)/4. Split its **output rows** as d = p[0:256] and j = p[256:260]. Compute G = reshape(sigmoid(up(SiLU(d))), [4,2048]).
3. The sublayer input is x = Σₛ G[s] ⊙ N[s] / 4. The up projection produces 8192 independent feature gates. The read reduces four streams to one vector.
4. Evaluate y = sublayer(x). Write X[s] ← X[s] + 2 sigmoid(j[s]) y. Each injection gate is scalar per stream/token. The residual has the identity carry with four independent writes. There is no learned 4×4 residual matrix, Sinkhorn iteration, gate softmax, extra sublayer RMSNorm, or HC bias in this checkpoint.
5. After block 39 do steps 1–3 with output_hc_norm, output_hc_down and output_hc_up. The down projection yields only d after division by four. Apply output.weight directly to x for 248320 logits. There is no separate output_norm.weight. The head is untied.

The optional draft graph uses block 40 independently. For each stream concatenate the normalized next-token embedding (nextn.enorm, replicated) with that stream’s slice of the previous wide state normalized **over all 8192 features** (nextn.hnorm). Apply nextn.eh_proj to each concatenated vector, then the block’s QSA/HC and MoE/HC operations. Its own nextn.hc_head_* read feeds the shared global LM head. [HF layer and mixer](https://github.com/huggingface/transformers/blob/4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1494-L1577) · [GGUF trunk and draft graphs](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/src/models/qwen4exp.cpp#L361-L682)

### Layer 1 lexical memory

The config's ple_layer_ids = [2] is one-based. The GGUF metadata qwen4exp.ple.layers = [1] is zero-based. There is one table, 160003584 rows × 128 features, padded to a multiple of 512. The 128 source embedding shards form a single row-indexed GGUF table. Sixteen independent row lookups per token produce one 2048-vector, head-major in bigram then trigram order.

Use raw tokenizer IDs. For history u₀, u₁, u₂ (current, previous, two back), fill missing history with 248044. A preceding 248044 makes it and all earlier history positions in this window 248044. A current 248044 keeps its own predecessor history, then becomes a boundary for the next token. Respect packed-sequence boundaries and fill masked input positions with 248044. This is **ple.eos_token_id**, distinct from tokenizer.ggml.eos_token_id = 248046. HF uses original IDs before multimodal embedding substitution. llama.cpp uses ple.image_token_id = 248056 for embedding-only image positions. There is no vocabulary normalization or lowercasing step. Retain the last two IDs across decode/prefill chunks.

The following are GGUF metadata values under qwen4exp.ple. The exact integer arrays can be used directly. The model stores no learned prime/hash tensor.

```
layer_multipliers = [23703573157769, 20109073645365, 8052911324071]
head_vocab_sizes  = [10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,
                     10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339]
head_offsets      = [0,10000019,20000098,30000201,40000322,50000461,60000602,70000771,
                     80000960,90001183,100001412,110001659,120001912,130002173,140002444,150002747]
b = (u0*m0) XOR (u1*m1)
c = b XOR (u2*m2)
row[h] = head_offsets[h] + ((b if h < 8 else c) mod head_vocab_sizes[h])
e = concat(table[row[0]], ..., table[row[15]])
```

Use 64-bit integer products and XOR throughout. The three multipliers are odd SplitMix64-derived constants (HF default seed 1234, PLE ordinal 0). The head sizes are the first sixteen primes ≥ 10000000 and offsets are exclusive prefix sums. The last 498 rows are padding (160003584 − 160003086). A 32-bit hash, FP32 round-trip of the multipliers, shared modulus, or modulo of the padded table gives incorrect rows.

Let K = reshape(ple_key(e),[4,2048]), V = ple_value(e). For each stream s compute z = dot(R(K[s],ple_norm_key[s]), R(X[s],ple_norm_query[s])) / sqrt(2048), then a = sigmoid(sign(z) sqrt(max(abs(z),10⁻⁶))). Set U[s] = a V and C[s] = R(U[s],ple_norm_conv[s]). On padded positions HF zeros U and C when its convolution mask is present. With flattened stream/channel index j and stored kernel w[k,j], compute

```
D[t,j] = SiLU(sum(k=0..3, w[k,j] * C[t - 3*(3-k), j]))
X[t,j] += U[t,j] + D[t,j]
```

The four taps use lags 9, 6, 3, 0. Carry nine prior normalized gated-value vectors across chunks. This convolution state is distinct from the two-ID hash history and the GDN convolution. [HF PLE and hash](https://github.com/huggingface/transformers/blob/4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L750-L1004) · [GGUF PLE graph](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/src/models/qwen4exp.cpp#L1287-L1520)

### Gated DeltaNet

Project x through attn_qkv_gate. Split output rows consecutively into raw Q[2048], K[2048], V[4096], Z[4096]. Only the first 8192 channels undergo the causal depthwise convolution. For each channel j convolve raw history at lags (3,2,1,0) with kernel taps (0,1,2,3), then apply SiLU. Partition Q and K into 16×128 and V into 32×128. Z bypasses the convolution. Project x through ssm_beta_alpha and split rows [0,32) for b and [32,64) for a.

HF numbers value heads in groups of two per Q/K head. **The GGUF converter transposes the two value-head axes** across V, Z, alpha/beta, A/dt, the V convolution channels and the output projection input columns. With file-order value head v use key/query head k = v mod 16. Its corresponding HF value head is 2k + floor(v/16). Using floor(v/2) directly on these GGUF values silently pairs the wrong heads. [Value-head conversion](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/conversion/qwen.py#L507-L519) · [Qwen4 converter inheritance](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/conversion/qwen4exp.py#L19-L26)

For each v use L(x) = x / sqrt(sum(x²)+10⁻⁶), k̂ = L(K[k]), q̂ = L(Q[k])/sqrt(128). State S has axes [key feature, value feature], initially zero, 128×128 per value head. For this token:

```
beta = sigmoid(b[v])
g    = ssm_a[v] * softplus(a[v] + ssm_dt.bias[v])
P    = exp(g) * S_old
d    = beta * (V[v] - Pᵀ k̂)
S    = P + k̂ dᵀ
y[v] = R(Sᵀ q̂, ssm_norm.weight) ⊙ sigmoid(Z[v])
out  = ssm_out(concat(y[0],...,y[31]))
```

ssm_a already stores −exp(A_log). Normalize output over 128 coordinates independently per value head, sharing the learned 128-vector. Convolution history stores the last three *raw* QKV vectors. Chunked prefill and token recurrence implement the same causal update. [HF recurrence](https://github.com/huggingface/transformers/blob/4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L385-L451) · [GGUF GDN graph](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/src/models/qwen4exp.cpp#L1098-L1228)

For comparison, the local Qwen3.8-27B-Uncensored-IQ4_XS GGUF block 0 has separate attn_qkv [5120,10240], attn_gate [5120,6144], ssm_beta and ssm_alpha [5120,48] each. Its 64-layer config gives 48 GDN layers and 16 full-attention layers, with 16 key heads, 48 value heads, 128-dimensional keys and values, and four convolution taps. Its state uses 48 matrices per GDN layer, its convolution covers 10240 channels, and its 128-coordinate gated norm uses SiLU(Z). Qwen4 uses 30 GDN layers, two values per key versus three, and sigmoid(Z). Both use RMS epsilon 10⁻⁶ and the same delta update. The 27B decoder normalizes its ordinary residual input with attn_norm; Qwen4 forms that input with the HC read. [Qwen3.8 official config](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json) · [27B graph family](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/src/models/qwen35.cpp)

### Qwen Sparse Attention

For head h in 0…15 split its 512 consecutive attn_q output features into Q[h,256], gate[h,256]. Thus head 0’s gate precedes head 1’s Q. Apply R over 256 to each Q head with attn_q_norm and each of the two K heads with attn_k_norm. V has two heads of 256 with no norm. Rotate the first **64** coordinates of Q and K. Grouped-query head h uses KV head floor(h/8). Append rotated K and unrotated V to the sequence cache.

For text position p, pair coordinate j with j+32 for j=0…31, angle p × 10000000^(−2j/64). Rotate (a,b) to (a cos−b sin, b cos+a sin). The remaining coordinates pass through. For three-axis positions, j mod 3 = 0,1,2 takes time,height,width respectively (11,11,10 frequencies). The HF interleaved section layout changes the source of the angle, while the rotation itself uses split halves. The same 64-coordinate rotary prefix applies to 128-dimensional indexer heads. RoPE frequencies are generated from metadata.

The indexer takes the same x as attention. Project to four 128-wide queries and one 128-wide raw key. Normalize each query per head with indexer.q_norm and rotate at query position. Group valid keys in consecutive groups of four in sequence order. For a complete group, take the FP32 arithmetic mean of its four **raw** keys, cast to projection dtype in HF, normalize with indexer.k_norm, then rotate at the **first** member's position. For each candidate complete group g compute score[g] = Σₕ max(0, dot(iQ[h], pooledK[g])) / sqrt(128). Mask noncausal and foreign-sequence groups. Choose up to 512 complete groups by top score, expand to all four physical KV positions apiece, and append every visible member of the unfinished final group (0–3) outside that budget. Invalid/padded slots are masked. Equal-score ordering follows the backend top-k implementation. Full keys and values for these selected **tokens** enter attention.

For each head compute softmax over selected causal positions of dot(Q[h],K[floor(h/8)])/16, accumulate their V using these probabilities, multiply elementwise by sigmoid(gate[h]), concatenate in head order, then project through attn_output. In an unpadded single sequence at visible length L, selected count = 4 min(floor(L/4),512) + (L mod 4). All causal positions survive through L=2051 inclusive. At L=2052 one complete group is dropped. **At L≤2048 the result is mathematically dense causal attention, and the HF graph still calls the indexer.** A dense short-context optimization can skip ranking, provided it retains or reconstructs indexer state before pruning starts. Bitwise equality across reduction orders is not guaranteed. [HF selection and attention](https://github.com/huggingface/transformers/blob/4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1184-L1491)

### MoE routing and expert computation

Using FFN HC input x, compute logits = ffn_gate_inp(x) for all 256 experts and FP32 softmax over all logits. Take the eight largest probabilities and divide each by the sum of those eight. HF casts weights back to logits dtype. Scale factor is 1. An expert e computes ffn_down_exps[e](SiLU(ffn_gate_exps[e](x)) ⊙ ffn_up_exps[e](x)). Sum the eight expert outputs with their normalized weights. Add sigmoid(dot(ffn_gate_inp_shexp,x)) times the shared expert, which uses the same SwiGLU formula with its own three shexp matrices. Both expert widths are 512. The shared expert runs every token, independently of the top-eight decision. Its scalar gate precedes the addition to the routed result. HC writes the sum into the four streams. [Router and experts](https://github.com/huggingface/transformers/blob/4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L651-L747) · [Router renormalization default](https://github.com/huggingface/transformers/blob/4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py#L156-L165)

## V100 PCIe 32 GB budget

Single sequence, batch-one ordinary decode, full-vocabulary logits, all base tensors in the file’s packed types, with only per_layer_token_embd on the host. The active column counts each active packed weight once, including embedded quantization scales. For an expert matrix take 8/256 of its bytes. For token_embd take one row; for output take the whole untied matrix. It includes all QSA indexer weights including norms, assuming a full indexer evaluation. A backend may skip the pooled-key norm between group completions or retain small weights in cache. Traffic counters on a real GPU need not reproduce this accounting convention.

| Component | File payload B | Resident GPU B | Active weight B/token |
|---|---:|---:|---:|
| LM head | 540,344,320 | 540,344,320 | 540,344,320 |
| Output HC | 8,421,376 | 8,421,376 | 8,421,376 |
| Host PLE table | 11,520,258,048 | 0 | 0 |
| Token embedding | 540,344,320 | 540,344,320 | 2,176 |
| GDN | 1,089,231,360 | 1,089,231,360 | 1,089,231,360 |
| Routed experts | 17,112,760,320 | 17,112,760,320 | 534,773,760 |
| Shared expert and gate | 134,021,120 | 134,021,120 | 134,021,120 |
| Router | 83,886,080 | 83,886,080 | 83,886,080 |
| Block HC | 361,922,560 | 361,922,560 | 361,922,560 |
| PLE | 22,446,080 | 22,446,080 | 22,446,080 |
| QSA attention | 289,689,600 | 289,689,600 | 289,689,600 |
| QSA indexer | 26,224,640 | 26,224,640 | 26,224,640 |
| MTP | 486,792,192 | 0 | 0 |
| **Total** | **32,216,342,016** | **20,209,291,776** | **3,090,963,072** |

IQ4_XS uses 136 bytes/256 values, IQ4_NL and Q4_0 each 18/32, Q8_0 uses 34/32, BF16 and F16 use 2 bytes/value and F32 uses 4. All dimensions here satisfy the block widths. The expert payload per selected matrix slice is 557056 bytes, so 40 × 8 × 3 × 557056 = 534773760 bytes per token. The gathered Q8_0 token row costs 2176 bytes. The lookup on the host reads 16 × 72 = **1152 packed bytes/token**, distinct from GPU weights. A CPU implementation that dequantizes those rows before transfer sends 4096 bytes as FP16 or 8192 as FP32. Actual page/cache-line traffic may be larger. [GGML block layouts](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/ggml/src/ggml-common.h)

With 32 GiB addressable, weights leave **14,150,446,592 bytes** before state, workspace, runtime reservations and allocator alignment. Loading draft weights too costs another 486,792,192 bytes, for 20,696,083,968 bytes resident. The host table uses 10.7291 GiB. The requested bandwidth gives 850,000,000,000 / 3,090,963,072 = **274.9952 tokens/s** for an ideal one-pass stream. This is a bandwidth model, not a V100 benchmark.

**Runtime memory depends on sequence count, capacity, cache dtype and backend.** With F32 delta state, one sequence needs 30 × 32 × 128² × 4 = 62,914,560 bytes. Raw GDN convolution history takes 30 × 3 × 8192 elements; PLE convolution history adds 9 × 8192 elements. The ten FP16 attention KV caches need 10 × 2 (K,V) × 2 heads × 256 × 2 bytes = **20,480 bytes per stored position per sequence**, even when attention reads only selected positions. The indexer also needs pooled keys and unfinished raw-key history. A compact implementation can retain 128 features per completed group per QSA layer and up to three raw keys plus group-start position per layer/sequence. llama.cpp uses its own cache layout and also stores raw index keys. At the configured 1,048,576 positions the FP16 main KV cache alone occupies 20 GiB. A full-length single sequence therefore exceeds this device’s capacity with the stated weights.

Actual HBM bytes per decode token further depend on state traffic, the number of cached positions, group scoring, kernel fusion, cache hits, reads of activations and packing/conversion. For example, reading and writing each FP32 delta state once adds 125,829,120 bytes/token. An ideal selected-only FP16 KV read with shared GQA fetches adds 20,480 × selected_count bytes if every selected KV row is fetched once, while a dense masked implementation may read the entire KV cache. The file gives an exact weight footprint and exact logical active subset under the stated assumptions. Exact allocator peak, physical traffic, and achieved throughput require a specific runtime configuration and measurement. [llama.cpp recurrent and sparse attention implementation](https://github.com/ggml-org/llama.cpp/blob/aa16847d7c49c1094d076dc8e1cdd2413b485a98/src/models/qwen4exp.cpp)

