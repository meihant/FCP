# 360M 8k matrix FLOPs audit

Read every original packed sample consumed by FCP through step 4555 and Vanilla
through its first three source-token segments. Use original global128/four-rank
update boundaries, including uneven final updates. Check cumulative source tokens,
training tokens and records against the original checkpoint metadata.

For each independent attention fragment of length n, sum S = n(n+1).
Let T be all input tokens, including ignored-label prefix positions.
The actual config has D=960, L=32, 15 query heads and 5 KV heads of size64,
intermediate size2560, and vocab49157 (FCP) /49153 (Vanilla).

Dense body weights excluding embedding/output head:
P = L * [D*(15*64) + 2*D*(5*64) + (15*64)*D + 3*D*2560]
  = 314572800.

Training convention (multiply-add counts as2):
- Dense body: 8*P*T (forward +2 backward +1 checkpoint recomputation).
- Causal QK and AV: 8*L*D*S (same 3+1 forward convention).
- Output head: 6*D*V*T (forward +2 backward; no body-checkpoint recomputation).

The Liger causal loss pads/shifts targets without shortening hidden states.
Its fused linear cross entropy projects every hidden position before applying
ignore_index. Its input and weight gradient matmuls likewise include all rows.
Thus supervised-token-only head counting underestimates this implementation.

These are exact integer sums for this stated algorithmic matrix-FLOP convention,
not measured device instructions. Full-body checkpoint recomputation is an
explicit convention: nonreentrant early stopping, FlashAttention internal
recomputation and kernel tiling are not resolved to hardware operations.
Scalar activation, RoPE, normalization, softmax, cross entropy, optimizer,
communication and I/O are excluded. Logging-only no_grad forwards and smoke runs
are excluded from the checkpoint's learning budget. Do not label this result
"exact executed GPU FLOPs" or compare it to a different FLOP convention.
