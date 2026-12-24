"""Batch the two sampled HF stages of the pinned local OpenFActScore scorer."""
from copy import copy
from pathlib import Path


class PromptQueue:
    """Record LM cache misses in order during OpenFActScore's prompt estimation pass."""

    def __init__(self, cache):
        """Keep the real response cache read-only while discovering uncached prompts."""
        self.cache = cache
        self.pending = {}

    def __contains__(self, key):
        """Collect each new sample-zero key and report whether the LM already has it."""
        if key in self.cache:
            return True
        if not key.endswith('_0'):
            raise ValueError('Unexpected OpenFActScore prompt cache key')
        self.pending[key] = key[:-2]
        return False


def collect_prompts(stage):
    """Return a shallow planning copy that uses the original prompt and retrieval code."""
    planner = copy(stage)
    planner.lm = copy(stage.lm)
    planner.lm.cache_dict = PromptQueue(stage.lm.cache_dict)
    return planner


def fill_cache(lm, queue, batch_size):
    """Decode uncached prompts in padded batches and store text for the upstream parser."""

    if not queue.pending:
        return 0
    if lm.logits or lm.mode not in ('afg', 'afv'):
        raise ValueError('Only text-based OLMo and Gemma scoring is supported')
    import torch
    from tqdm import tqdm
    if lm.model is None:
        lm.load_model()
    # Match HFmodel._generate in non-logit mode. Left padding keeps each last
    # input token at the right edge. Decode only tokens beyond the padded width.
    tokenizer = lm.tokenizer
    tokenizer.padding_side = 'left'
    limit = 128 if lm.mode == 'afg' else 3
    keys = list(queue.pending)
    batches = range(0, len(keys), batch_size)
    for start in tqdm(batches, desc=f'{lm.mode} batch={batch_size}'):
        chunk = keys[start:start + batch_size]
        prompts = [queue.pending[key] for key in chunk]
        if lm.use_chat:
            prompts = lm.chat_formatter(prompts)
        encoded = tokenizer(prompts, padding=True, return_tensors='pt')
        ids = encoded['input_ids'].to(lm.model.device)
        mask = encoded['attention_mask'].to(lm.model.device)
        with torch.inference_mode():
            output = lm.model.generate(
                ids, attention_mask=mask, max_new_tokens=limit,
                do_sample=True, num_beams=1, return_dict_in_generate=False,
            )
        texts = tokenizer.batch_decode(output[:, ids.shape[1]:].cpu(), skip_special_tokens=True)
        for key, text in zip(chunk, texts, strict=True):
            # Both stages consume only text with is_logits=False.
            lm.cache_dict[key] = (text, None)
            lm.add_n += 1
        if (start // batch_size + 1) % 20 == 0:
            lm.save_cache()
    lm.save_cache()
    return len(batches)


def score_batched(fs, topics, texts, afg_batch, afv_batch):
    """Batch sentence decomposition and fact verification, retaining upstream NPM and scores."""
    from factscore.abstain_detection import is_response_abstained
    from factscore.atomic_facts import AtomicFactGenerator

    source = 'enwiki-20230401'
    fs.register_knowledge_source(source)
    afg = AtomicFactGenerator(
        model_name=fs.afg_model, demon_dir=str(Path(fs.data_dir) / 'demos'),
        key_path=fs.openai_key, af_cache_file=str(Path(fs.cache_dir) / 'InstructGPT.pkl'),
    )
    # The pinned estimator visits exactly the same LM keys without generating.
    planner = collect_prompts(afg)
    active = [not is_response_abstained(text, fs.abstain_detection_type) for text in texts]
    for use, text in zip(active, texts, strict=True):
        if use:
            planner.run(text, cost_estimate='consider_cache')
    afg_calls = fill_cache(afg.lm, planner.lm.cache_dict, afg_batch)
    atomic = []
    for use, text in zip(active, texts, strict=True):
        if not use:
            atomic.append(None)
            continue
        pairs, _ = afg.run(text)
        atomic.append([fact for _, facts in pairs for fact in facts] or None)
    afg.lm.unload_model()

    planner = collect_prompts(fs)
    for topic, text, facts in zip(topics, texts, atomic, strict=True):
        if facts:
            planner._get_score(topic, text, facts, source, cost_estimate='consider_cache')
    afv_calls = fill_cache(fs.lm, planner.lm.cache_dict, afv_batch)
    result = fs.get_score(topics, texts, atomic_facts=atomic, knowledge_source=source,
                          gamma=10, verbose=True)
    result.update(afg_batches_generated=afg_calls, afv_batches_generated=afv_calls)
    return result
