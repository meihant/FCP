"""Corpus extraction backends using the frozen high-recall prompt."""
import argparse
import asyncio
import os
from triples_extraction_pipeline.prompts import SYSTEM, USER_TMPL
from eval.query_guided_triple_extraction_pipeline import EXTRACTION_SAMPLING, extraction_failure_reason
from eval.triple_parsing import parse_triples_with_audit


def parse_model_output(full_content, original_text, finish_reason='stop'):
    """Recover explicit triples with query-guided syntax repairs, without deduplication.

    Preserve raw output and diagnostics; length/repetition warnings retain facts.
    An aborted completion or an output with no recoverable facts remains an error.
    """
    if not isinstance(full_content, str):
        return dict(text=original_text, error='Empty model response', raw_output=full_content)
    blocks, audit = parse_triples_with_audit(full_content)
    reason = extraction_failure_reason(blocks, finish_reason)
    result = dict(text=original_text, raw_output=full_content, parse_audit=audit,
                  finish_reason=finish_reason, extraction_warning=reason)
    if finish_reason not in ('stop', 'length') or not blocks:
        return dict(result, error=reason or 'No recoverable triples')
    return dict(result, facts='\n'.join(blocks))


class VLLMBatchGenerator:
    """Bounded asynchronous completion requests in input order."""

    def __init__(self, base_url, model_name, think=False, api_key=None, max_new_tokens=2048,
                 max_concurrency=64, timeout=360, tokenizer=None, revision=None):
        """Configure the endpoint and a tokenizer matching the pinned served model."""
        if max_new_tokens <= 0 or max_concurrency <= 0:
            raise ValueError('Token and concurrency limits must be positive')
        self.url = base_url.rstrip('/') + '/v1/completions'
        self.model_name = model_name
        self.think = think
        self.max_new_tokens = max_new_tokens
        self.max_concurrency = max_concurrency
        self.timeout = timeout
        self.headers = {'Authorization': 'Bearer ' + (api_key or os.environ.get('VLLM_API_KEY', 'EMPTY'))}
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.tokenizer = tokenizer

    async def _fetch(self, session, text):
        """Request one completion with the shared non-thinking extraction settings."""
        prompt = self.tokenizer.apply_chat_template(
            [{'role': 'system', 'content': SYSTEM},
             {'role': 'user', 'content': USER_TMPL.format(TEXT=text)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=self.think)
        payload = dict(model=self.model_name, prompt=prompt,
                       max_tokens=self.max_new_tokens, **EXTRACTION_SAMPLING)
        try:
            async with session.post(self.url, json=payload, headers=self.headers) as response:
                response.raise_for_status()
                result = await response.json()
            choice = result['choices'][0]
            return parse_model_output(choice['text'], text, choice.get('finish_reason'))
        except Exception as error:
            return dict(text=text, error=f'{type(error).__name__}: {error}')

    async def __call__(self, texts):
        """Return exactly one result for every input, preserving order."""
        import aiohttp
        connector = aiohttp.TCPConnector(limit=self.max_concurrency)
        timeout = aiohttp.ClientTimeout(total=self.timeout)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            return await asyncio.gather(*(self._fetch(session, text) for text in texts))


class LocalGenerator:
    """Optional direct backend retained for human-quality experiments."""

    def __init__(self, model_path, think=False):
        """Load a local Transformers generator with the corpus prompt."""
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
        self.think = think
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map='auto')
        self.pipeline = pipeline('text-generation', model=model, tokenizer=self.tokenizer)

    def __call__(self, text):
        """Generate and parse triples for one source passage."""
        prompt = self.tokenizer.apply_chat_template(
            [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': USER_TMPL.format(TEXT=text)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=self.think)
        from transformers import set_seed
        set_seed(EXTRACTION_SAMPLING['seed'])
        sampling = {key: EXTRACTION_SAMPLING[key] for key in
                    ('temperature', 'top_p', 'top_k', 'min_p', 'repetition_penalty')}
        import torch
        inputs = self.tokenizer(prompt, return_tensors='pt', add_special_tokens=False)
        inputs = inputs.to(self.pipeline.model.get_input_embeddings().weight.device)
        size = inputs['input_ids'].shape[1]
        with torch.inference_mode():
            output = self.pipeline.model.generate(**inputs, max_new_tokens=2048,
                                                   do_sample=True, **sampling)
        raw = self.tokenizer.decode(output[0, size:], skip_special_tokens=True)
        reason = 'length' if output.shape[1] - size >= 2048 else 'stop'
        return parse_model_output(raw, text, reason)


async def main():
    """Extract one example using either the local or server backend."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['local', 'vllm_batch'], default='local')
    parser.add_argument('--model_path', default='Qwen/Qwen3-8B')
    parser.add_argument('--api_url', default='http://127.0.0.1:8000')
    parser.add_argument('--think', action='store_true')
    parser.add_argument('--text', default='George Orwell wrote Nineteen Eighty-Four.')
    args = parser.parse_args()
    if args.mode == 'local':
        print(LocalGenerator(args.model_path, args.think)(args.text))
    else:
        print(await VLLMBatchGenerator(args.api_url, args.model_path, args.think)([args.text]))


if __name__ == '__main__':
    asyncio.run(main())
