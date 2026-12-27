"""Reference KV-cache reuse engine for HuggingFace transformer models.

One prompt is laid out as ``context | query``:

* ``context`` — all tokens covered by the chunk-wise KV cache (the static
  prefix tokens plus the retrieved chunks), occupying positions ``0..C-1``.
* ``query`` — the query-side prompt tokens (question + answer cue), always
  recomputed, occupying positions ``C..C+Q-1``.

The engine only needs the standard Llama/Qwen2-style module names:
``model.model.layers[i]`` with ``input_layernorm``, ``self_attn`` (``q_proj``,
``k_proj``, ``v_proj``, ``o_proj``, ``scaling``, ``head_dim``),
``post_attention_layernorm``, ``mlp``; ``model.model.embed_tokens``;
``model.model.rotary_emb``; ``model.model.norm``; ``model.lm_head``.
Optional per-head projection norms ``self_attn.q_norm`` / ``k_norm`` (Qwen3,
Gemma3) are applied on the ``[rows, heads, head_dim]`` view before RoPE, as
the model's own attention does; ``tests/test_engine_qwen3.py`` covers that
family on a tiny Qwen3 model.

Four procedures run on the same prompt:

====================  ========================================================
``full``              ordinary prefill of the whole prompt (accuracy reference)
``naive``             reuse the chunk-wise cached KV for every context token
``prophetkv``         Stage-I query pass -> alpha -> fuse -> top-p ->
                      Stage-II pruned recomputation
``cacheblend``        HKVD selection at a check layer + partial recomputation
====================  ========================================================

All methods return a dict with ``logits`` (next-token logits, ``[vocab]``),
``k`` / ``v`` (per-layer KV state ``[kv_heads, C+Q, head_dim]`` ready for
``greedy_generate``), and the selection details where applicable.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import Tensor

from .rope import apply_inverse_rope, apply_rope
from .scoring import (
    alpha_from_attention,
    context_attention,
    fuse_layer_scores,
    hkvd_scores,
    select_top_k,
    select_top_p,
    top_p_count,
)

__all__ = ["BlendEngine"]


class BlendEngine:
    """Runs the KV-reuse procedures above on a HuggingFace causal LM."""

    def __init__(self, model, softmax_domain: str = "context"):
        if softmax_domain not in ("context", "full"):
            raise ValueError("softmax_domain must be 'context' or 'full'")
        self.model = model
        self.config = model.config
        self.layers = model.model.layers
        self.num_layers = len(self.layers)
        attn0 = self.layers[0].self_attn
        self.head_dim = attn0.head_dim
        self.num_heads = self.config.num_attention_heads
        self.num_kv_heads = self.config.num_key_value_heads
        if self.num_kv_heads is None:
            self.num_kv_heads = self.num_heads
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")
        self.n_rep = self.num_heads // self.num_kv_heads
        self.scaling = attn0.scaling
        # "context": alpha uses softmax over the context keys alone (Algorithm 1).
        # "full":    alpha uses the full causal attention weights incl. query keys.
        self.softmax_domain = softmax_domain

    # ------------------------------------------------------------------ basics
    def _dtype(self):
        return next(self.model.parameters()).dtype

    def embed(self, ids: Tensor) -> Tensor:
        return self.model.model.embed_tokens(ids)

    def rope_tables(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        """``(cos, sin)`` for ``positions``, shape ``[len(positions), head_dim]``,
        taken from the model's own rotary embedding."""
        x = torch.empty(
            1, positions.numel(), 1, device=positions.device, dtype=self._dtype()
        )
        cos, sin = self.model.model.rotary_emb(x, positions.unsqueeze(0))
        return cos[0], sin[0]

    def _qkv(self, layer, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Project hidden states ``[R, hidden]`` to ``q`` ``[H, R, d]``,
        ``k`` and ``v`` ``[Hkv, R, d]`` (pre-RoPE).

        Some attention blocks normalise the projections per head before RoPE
        (``q_norm`` / ``k_norm``: Qwen3, Gemma3, ...).  When the block has
        them, they run on the ``[R, heads, d]`` view exactly as in the
        model's own ``forward`` (Qwen3: ``q_norm(q_proj(x).view(...))``).
        """
        attn = layer.self_attn
        r = x.shape[0]
        q = attn.q_proj(x).view(r, self.num_heads, self.head_dim)
        k = attn.k_proj(x).view(r, self.num_kv_heads, self.head_dim)
        v = attn.v_proj(x).view(r, self.num_kv_heads, self.head_dim)
        q_norm = getattr(attn, "q_norm", None)
        k_norm = getattr(attn, "k_norm", None)
        if q_norm is not None:
            q = q_norm(q)
        if k_norm is not None:
            k = k_norm(k)
        return q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)

    def _repeat_kv(self, x: Tensor) -> Tensor:
        """``[Hkv, S, d] -> [H, S, d]`` (grouped-query attention)."""
        if self.n_rep == 1:
            return x
        return x.repeat_interleave(self.n_rep, dim=0)

    def _attend(
        self,
        q: Tensor,
        k_full: Tensor,
        v_full: Tensor,
        allow: Optional[Tensor] = None,
        need_probs: bool = False,
        is_causal: bool = False,
    ) -> tuple[Tensor, Optional[Tensor]]:
        """Attention for explicit query rows.

        ``q`` ``[H, R, d]``; ``k_full`` / ``v_full`` ``[Hkv, S, d]``;
        ``allow`` ``[R, S]`` boolean (True = may attend); ``is_causal`` for
        the case rows == columns (standard causal prefill, uses SDPA's fast
        path).

        Returns ``(out, probs)``: ``out`` ``[R, H*d]`` before ``o_proj``;
        ``probs`` float32 (float64 for a float64 model) ``[H, R, S]`` only when
        ``need_probs`` (dense matmul path), else ``None`` (memory-efficient SDPA
        path).
        """
        kr = self._repeat_kv(k_full)
        vr = self._repeat_kv(v_full)
        if need_probs:
            # scores are needed for the selection: compute them in float32
            # (q is small here: |Q| rows); a float64 model keeps float64 so
            # the reference-parity tests can use a 1e-9 tolerance.
            acc = torch.float64 if q.dtype == torch.float64 else torch.float32
            score = torch.matmul(q.to(acc), kr.to(acc).transpose(-1, -2)) * self.scaling
            score.masked_fill_(~allow.unsqueeze(0), float("-inf"))
            probs = torch.softmax(score, dim=-1)
            out = torch.matmul(probs.to(q.dtype), vr)
        elif is_causal:
            out = torch.nn.functional.scaled_dot_product_attention(
                q.unsqueeze(0), kr.unsqueeze(0), vr.unsqueeze(0),
                is_causal=True, scale=self.scaling,
            )[0]
            probs = None
        else:
            out = torch.nn.functional.scaled_dot_product_attention(
                q.unsqueeze(0), kr.unsqueeze(0), vr.unsqueeze(0),
                attn_mask=allow, scale=self.scaling,
            )[0]
            probs = None
        out = out.transpose(0, 1).contiguous().view(q.shape[1], self.num_heads * self.head_dim)
        return out, probs

    # ------------------------------------------------------- chunk KV cache
    @torch.no_grad()
    def chunk_kv(self, ids: Tensor) -> tuple[list[Tensor], list[Tensor]]:
        """Prefill ONE isolated chunk at positions ``0..len-1``.

        Returns per-layer ``(K, V)`` where ``K`` is stored **without** RoPE
        (inverse-rotated back) and ``V`` as computed; shapes ``[Hkv, L, d]``.
        """
        out = self.model(input_ids=ids.unsqueeze(0), use_cache=True)
        legacy = out.past_key_values.to_legacy_cache()
        cos, sin = self.rope_tables(torch.arange(ids.numel(), device=ids.device))
        ks, vs = [], []
        for k, v in legacy:
            ks.append(apply_inverse_rope(k[0], cos, sin))
            vs.append(v[0])
        return ks, vs

    @torch.no_grad()
    def assemble_context(
        self, chunk_states: Sequence[tuple[list[Tensor], list[Tensor]]]
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Concatenate chunk states in prompt order and apply RoPE at the
        runtime context positions ``0..C-1``.  Returns ``(k_layers, v_layers)``
        with shape ``[Hkv, C, d]`` each (post-RoPE, ready to use)."""
        device = chunk_states[0][0][0].device
        c = sum(int(cs[1][0].shape[1]) for cs in chunk_states)
        cos, sin = self.rope_tables(torch.arange(c, device=device))
        ks, vs = [], []
        for l in range(self.num_layers):
            k_pre = torch.cat([cs[0][l] for cs in chunk_states], dim=1)
            v = torch.cat([cs[1][l] for cs in chunk_states], dim=1)
            ks.append(apply_rope(k_pre, cos, sin))
            vs.append(v)
        return ks, vs

    # ---------------------------------------------------------- Stage I pass
    @torch.no_grad()
    def query_pass(
        self,
        ctx_k: Sequence[Tensor],
        ctx_v: Sequence[Tensor],
        query_ids: Tensor,
        query_positions: Optional[Tensor] = None,
    ) -> dict:
        """ProphetKV Stage I: run only the query tokens through all layers
        against the cached context KV.

        Returns dict: ``alpha`` ``[L, C]``, ``logits`` ``[Q, vocab]``,
        ``k_q`` / ``v_q`` per layer ``[Hkv, Q, d]`` (the query KV under the
        cached context).
        """
        c = ctx_k[0].shape[1]
        q_len = query_ids.numel()
        device = query_ids.device
        if query_positions is None:
            query_positions = torch.arange(c, c + q_len, device=device)
        h = self.embed(query_ids)
        cos, sin = self.rope_tables(query_positions)
        qmask = torch.ones(q_len, q_len, dtype=torch.bool, device=device).tril_()
        ctx_mask = torch.ones(q_len, c, dtype=torch.bool, device=device)
        allow = torch.cat([ctx_mask, qmask], dim=1)  # [Q, C+Q]
        alphas, k_q, v_q = [], [], []
        for l, layer in enumerate(self.layers):
            x = layer.input_layernorm(h)
            q, k, v = self._qkv(layer, x)
            q = apply_rope(q, cos[None], sin[None])
            k = apply_rope(k, cos[None], sin[None])
            k_q.append(k)
            v_q.append(v)
            k_full = torch.cat([ctx_k[l], k], dim=1)  # [Hkv, C+Q, d]
            v_full = torch.cat([ctx_v[l], v], dim=1)
            out, probs = self._attend(q, k_full, v_full, allow, need_probs=True)
            # [H, Q, C] context columns of the full causal softmax
            if self.softmax_domain == "context":
                w_ctx = context_attention(probs, c)
            else:
                w_ctx = probs[:, :, :c]
            alphas.append(alpha_from_attention(w_ctx))  # [C]
            h = h + layer.self_attn.o_proj(out)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        h = self.model.model.norm(h)
        logits = self.model.lm_head(h)
        return {
            "alpha": torch.stack(alphas, dim=0),
            "logits": logits,
            "k_q": k_q,
            "v_q": v_q,
        }

    # --------------------------------------------------- partial row forward
    @torch.no_grad()
    def _partial_forward(
        self,
        ctx_k: Sequence[Tensor],
        ctx_v: Sequence[Tensor],
        ctx_ids: Tensor,
        T: Tensor,
        query_ids: Tensor,
        query_positions: Optional[Tensor],
        start_layer: int,
        h_rows: Optional[Tensor] = None,
    ) -> tuple[Tensor, list[Tensor], list[Tensor]]:
        """ProphetKV Stage II core: one pruned forward pass over the rows
        ``T`` (context indices) + every query token, from ``start_layer`` to
        the last layer.

        At each layer the rows' fresh K/V are scattered into the cached
        context KV at ``T``; the query rows' fresh K/V are appended; rows
        attend causally (by absolute position) over ``[context | query]``.

        Returns ``(logits [R, vocab], k_final, v_final)`` where ``k_final[l]``
        for ``l >= start_layer`` is the ``[Hkv, C+Q, d]`` state and for
        ``l < start_layer`` the unchanged cache ``ctx_k[l]``.
        """
        c = ctx_k[0].shape[1]
        q_len = query_ids.numel()
        device = ctx_ids.device
        T = T.to(device=device, dtype=torch.long)
        n_t = int(T.numel())
        if query_positions is None:
            query_positions = torch.arange(c, c + q_len, device=device)
        query_positions = query_positions.to(device)
        if h_rows is None:
            rows_ids = torch.cat([ctx_ids[T], query_ids])
            h = self.embed(rows_ids)
        else:
            h = h_rows
        row_pos = torch.cat([T, query_positions])  # context positions == indices
        # absolute position of every key column: context 0..C-1, query at query_positions
        col_pos = torch.cat([torch.arange(c, device=device), query_positions])
        allow = col_pos.unsqueeze(0) <= row_pos.unsqueeze(1)  # [R, C+Q]
        default_q_pos = torch.arange(c, c + q_len, device=device)
        is_causal = n_t == c and bool(torch.equal(T, col_pos[:c])) and bool(
            torch.equal(query_positions, default_q_pos)
        )
        cos, sin = self.rope_tables(row_pos)
        k_final: list[Tensor] = [None] * self.num_layers  # type: ignore[list-item]
        v_final: list[Tensor] = [None] * self.num_layers  # type: ignore[list-item]
        for l in range(self.num_layers):
            if l < start_layer:
                k_final[l] = ctx_k[l]
                v_final[l] = ctx_v[l]
                continue
            layer = self.layers[l]
            x = layer.input_layernorm(h)
            q, k, v = self._qkv(layer, x)
            q = apply_rope(q, cos[None], sin[None])
            k = apply_rope(k, cos[None], sin[None])
            full_k = ctx_k[l].clone()
            full_v = ctx_v[l].clone()
            if n_t:
                full_k[:, T, :] = k[:, :n_t, :]
                full_v[:, T, :] = v[:, :n_t, :]
            full_k = torch.cat([full_k, k[:, n_t:, :]], dim=1)
            full_v = torch.cat([full_v, v[:, n_t:, :]], dim=1)
            out, _ = self._attend(q, full_k, full_v, allow, is_causal=is_causal)
            h = h + layer.self_attn.o_proj(out)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            k_final[l] = full_k
            v_final[l] = full_v
        h = self.model.model.norm(h)
        logits = self.model.lm_head(h)
        return logits, k_final, v_final

    # ------------------------------------------------------------- procedures
    @torch.no_grad()
    def full(self, ctx_ids: Tensor, query_ids: Tensor) -> dict:
        """Ordinary prefill of the whole prompt (HF forward, reference).

        An all-None ``attention_mask`` mapping is passed so transformers takes
        SDPA's causal fast path (``is_causal=True``, GQA kernel) instead of
        building a 4-D mask that falls back to the math kernel and
        materialises an N x N matrix.
        """
        ids = torch.cat([ctx_ids, query_ids])
        kwargs = {}
        if getattr(self.config, "_attn_implementation", None) == "sdpa":
            # An all-None attention_mask mapping makes transformers skip
            # building the 4-D causal mask; sdpa then takes is_causal=True.
            # (Under eager attention a None mask would drop the causal mask
            # entirely, so only use it for sdpa.)
            layer_types = getattr(self.config, "layer_types", None) or ["full_attention"]
            kwargs["attention_mask"] = {t: None for t in set(layer_types)}
        out = self.model(
            input_ids=ids.unsqueeze(0),
            use_cache=True,
            logits_to_keep=1,
            **kwargs,
        )
        legacy = out.past_key_values.to_legacy_cache()
        k = [kk[0] for kk, _ in legacy]
        v = [vv[0] for _, vv in legacy]
        return {"logits": out.logits[0, -1], "k": k, "v": v, "selected": None}

    @torch.no_grad()
    def naive(
        self,
        ctx_k: Sequence[Tensor],
        ctx_v: Sequence[Tensor],
        query_ids: Tensor,
        query_positions: Optional[Tensor] = None,
    ) -> dict:
        """Reuse the cached KV for all context tokens; compute only the query."""
        qp = self.query_pass(ctx_k, ctx_v, query_ids, query_positions)
        k = [torch.cat([ctx_k[l], qp["k_q"][l]], dim=1) for l in range(self.num_layers)]
        v = [torch.cat([ctx_v[l], qp["v_q"][l]], dim=1) for l in range(self.num_layers)]
        return {
            "logits": qp["logits"][-1],
            "k": k,
            "v": v,
            "selected": None,
            "alpha": qp["alpha"],
        }

    @torch.no_grad()
    def prophetkv(
        self,
        ctx_k: Sequence[Tensor],
        ctx_v: Sequence[Tensor],
        ctx_ids: Tensor,
        query_ids: Tensor,
        p: float = 0.2,
        query_positions: Optional[Tensor] = None,
    ) -> dict:
        """ProphetKV: Stage I query pass -> alpha -> Eq. 7 fusion -> top-p ->
        Stage II pruned recomputation of the one global set T_p."""
        qp = self.query_pass(ctx_k, ctx_v, query_ids, query_positions)
        fused = fuse_layer_scores(qp["alpha"])  # [C]
        T = select_top_p(fused, p)
        logits, kf, vf = self._partial_forward(
            ctx_k, ctx_v, ctx_ids, T, query_ids, query_positions, start_layer=0
        )
        return {
            "logits": logits[-1],
            "k": kf,
            "v": vf,
            "selected": T,
            "alpha": qp["alpha"],
            "fused": fused,
        }

    @torch.no_grad()
    def cacheblend(
        self,
        ctx_k: Sequence[Tensor],
        ctx_v: Sequence[Tensor],
        ctx_ids: Tensor,
        query_ids: Tensor,
        check_layer: int = 1,
        recomp_ratio: float = 0.2,
    ) -> dict:
        """CacheBlend baseline: full prefill through ``check_layer``, HKVD
        selection (``§4.1``: squared L2 deviation of V, reference
        implementation), then partial recomputation of ``T ∪ query`` above.

        Mirrors ``YaoJiayi/CacheBlend``: the check layer's attention for the
        selected rows uses the fresh full K/V; layers above the check layer
        scatter the selected rows into the cached KV.  One divergence: the
        causal mask here is exact (the reference used a bottom-right block
        mask, an approximation).
        """
        if not (0 <= check_layer < self.num_layers):
            raise ValueError(
                f"check_layer must be in [0, {self.num_layers - 1}], got {check_layer}"
            )
        c = ctx_k[0].shape[1]
        q_len = query_ids.numel()
        n = c + q_len
        device = ctx_ids.device
        all_ids = torch.cat([ctx_ids, query_ids])
        all_pos = torch.arange(n, device=device)
        h = self.embed(all_ids)
        cos, sin = self.rope_tables(all_pos)
        full_allow = torch.ones(n, n, dtype=torch.bool, device=device).tril_()
        fresh_k: list[Tensor] = [None] * self.num_layers  # type: ignore[list-item]
        fresh_v: list[Tensor] = [None] * self.num_layers  # type: ignore[list-item]
        for l in range(check_layer):
            layer = self.layers[l]
            x = layer.input_layernorm(h)
            q, k, v = self._qkv(layer, x)
            q = apply_rope(q, cos[None], sin[None])
            k = apply_rope(k, cos[None], sin[None])
            fresh_k[l] = k
            fresh_v[l] = v
            out, _ = self._attend(q, k, v, full_allow, is_causal=True)
            h = h + layer.self_attn.o_proj(out)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        cl = check_layer
        layer = self.layers[cl]
        x = layer.input_layernorm(h)
        q, k, v = self._qkv(layer, x)
        q = apply_rope(q, cos[None], sin[None])
        k = apply_rope(k, cos[None], sin[None])
        fresh_k[cl] = k
        fresh_v[cl] = v
        # HKVD scores over the context tokens only (cached V at this layer).
        scores = hkvd_scores(v[:, :c, :], ctx_v[cl])
        T = select_top_k(scores, top_p_count(c, recomp_ratio))
        q_idx = torch.arange(c, n, device=device)
        rows = torch.cat([T, q_idx])
        row_pos = all_pos[rows]
        allow_rows = all_pos.unsqueeze(0) <= row_pos.unsqueeze(1)
        out, _ = self._attend(q[:, rows, :], k, v, allow_rows)
        h_rows = h[rows] + layer.self_attn.o_proj(out)
        h_rows = h_rows + layer.mlp(layer.post_attention_layernorm(h_rows))
        logits, kf, vf = self._partial_forward(
            ctx_k, ctx_v, ctx_ids, T, query_ids, None, start_layer=cl + 1, h_rows=h_rows
        )
        for l in range(cl + 1):
            kf[l] = fresh_k[l]
            vf[l] = fresh_v[l]
        return {
            "logits": logits[-1],
            "k": kf,
            "v": vf,
            "selected": T,
            "hkvd": scores,
        }

    # -------------------------------------------------------------- decoding
    def cache_from_kv(self, k_list: Sequence[Tensor], v_list: Sequence[Tensor]):
        """Build a HuggingFace ``DynamicCache`` from per-layer ``[Hkv, S, d]``."""
        from transformers.cache_utils import DynamicCache

        legacy = tuple(
            (k.unsqueeze(0), v.unsqueeze(0)) for k, v in zip(k_list, v_list)
        )
        return DynamicCache.from_legacy_cache(legacy)

    @torch.no_grad()
    def greedy_generate(
        self,
        first_logits: Tensor,
        k_list: Sequence[Tensor],
        v_list: Sequence[Tensor],
        max_new_tokens: int = 16,
        eos_token_ids: Optional[set[int]] = None,
    ) -> list[int]:
        """Greedy decode after a full ``[context | query]`` KV state."""
        cache = self.cache_from_kv(k_list, v_list)
        out: list[int] = []
        tok = first_logits.argmax(dim=-1).view(1)
        eos = eos_token_ids or set()
        for i in range(max_new_tokens):
            tid = int(tok.item())
            out.append(tid)
            if tid in eos or i == max_new_tokens - 1:
                break
            o = self.model(input_ids=tok.view(1, 1), past_key_values=cache, use_cache=True)
            tok = o.logits[0, -1].argmax(dim=-1)
        return out
