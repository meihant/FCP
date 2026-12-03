"""Fact-aware repetition penalty for LMLM (retriever/asker) generation.

vLLM's built-in ``repetition_penalty`` penalizes *every* token that appears in
the prompt + output. For LMLM models that is wrong: the retrieved fact span
(injected verbatim as ``<FACT>{answer}</FACT>``) and the structural special
tokens get re-fed every generation round, so the built-in penalty discourages
the model from copying the retrieved answer into the in-text fact span.

This module provides a custom penalty that re-implements vLLM's presence-based
repetition penalty but **only counts tokens that occur outside ``<FACT>…</FACT>``
spans and are not LMLM structural tokens**. Consequences:

* ``<FACT>`` / ``</FACT>`` / ``</QUESTION>`` etc. are never penalized.
* Tokens inside a retrieved fact span are never penalized, so the model may
  copy the retrieved answer verbatim.
* A token's *first* appearance in prose (e.g. copying the answer right after
  ``</FACT>``) is not penalized — only genuine prose-level repetition is.

It is delivered as a vLLM v1 ``AdapterLogitsProcessor``: the per-request penalty
is enabled by passing ``SamplingParams.extra_args`` (see
``fact_penalty_sampling_kwargs``) and the processor class is registered at engine
init via ``LLM(logits_processors=[FactAwareRepetitionLogitsProcessor])``.
"""

from __future__ import annotations

import torch
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

# extra_args key under which the per-request config is passed.
FACT_REP_KEY = "fact_rep_penalty"


def fact_penalty_sampling_kwargs(
    repetition_penalty: float,
    fact_aware: bool,
    fact_start_id: int,
    fact_end_id: int,
    exempt_ids,
) -> tuple[float, dict | None]:
    """Build the ``(repetition_penalty, extra_args)`` for ``SamplingParams``.

    When ``fact_aware`` is on (and a non-trivial penalty is requested) vLLM's
    built-in penalty is disabled (returned as 1.0) and the penalty is routed
    through ``extra_args`` to ``FactAwareRepetitionLogitsProcessor`` instead.
    Otherwise the penalty is returned unchanged with no ``extra_args``.
    """
    if fact_aware and repetition_penalty != 1.0:
        extra = {
            FACT_REP_KEY: float(repetition_penalty),
            "fact_start_id": int(fact_start_id),
            "fact_end_id": int(fact_end_id),
            "exempt_ids": [int(t) for t in exempt_ids if t is not None],
        }
        return 1.0, extra
    return repetition_penalty, None


def _make_penalty_fn(penalty, fact_start_id, fact_end_id, exempt_ids):
    """Per-request callable: presence-based penalty over non-fact, non-special tokens.

    Signature is 3-arg ``(prompt_token_ids, output_token_ids, logits)`` so the
    adapter feeds both the prompt and the (live) output token list. State is kept
    in the closure and updated incrementally across decode steps (the adapter
    reuses this callable for the lifetime of the request).
    """
    exempt = set(exempt_ids)
    state = {"prompt_done": False, "scanned": 0, "in_fact": False, "penalize": set()}

    def _fn(prompt_token_ids, output_token_ids, logits):
        pen = state["penalize"]
        in_fact = state["in_fact"]

        def _consume(tok):
            nonlocal in_fact
            if tok == fact_start_id:
                in_fact = True
            elif tok == fact_end_id:
                in_fact = False
            elif not in_fact and tok not in exempt:
                pen.add(tok)

        if not state["prompt_done"]:
            for t in (prompt_token_ids or ()):
                _consume(t)
            state["prompt_done"] = True

        i = state["scanned"]
        while i < len(output_token_ids):
            _consume(output_token_ids[i])
            i += 1
        state["scanned"] = len(output_token_ids)
        state["in_fact"] = in_fact

        if pen:
            idx = torch.tensor(list(pen), device=logits.device, dtype=torch.long)
            vals = logits.index_select(0, idx)
            logits.index_copy_(0, idx, torch.where(vals > 0, vals / penalty, vals * penalty))
        return logits

    return _fn


class FactAwareRepetitionLogitsProcessor(AdapterLogitsProcessor):
    """Repetition penalty that exempts ``<FACT>…</FACT>`` spans + structural tokens.

    No-op for any request that does not set ``extra_args[FACT_REP_KEY]`` to a
    value != 1.0, so it is safe to always register.
    """

    def is_argmax_invariant(self) -> bool:
        # A repetition penalty can change which token is the argmax.
        return False

    def new_req_logits_processor(self, params):
        extra = getattr(params, "extra_args", None) or {}
        penalty = extra.get(FACT_REP_KEY)
        if not penalty or penalty == 1.0:
            return None
        return _make_penalty_fn(
            float(penalty),
            int(extra["fact_start_id"]),
            int(extra["fact_end_id"]),
            extra.get("exempt_ids", []),
        )
