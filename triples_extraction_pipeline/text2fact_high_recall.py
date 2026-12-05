"""Corpus extraction backends using the frozen high-recall prompt."""
import argparse
import asyncio
import os
from triples_extraction_pipeline.prompts import SYSTEM, USER_TMPL
from triples_extraction_pipeline.find_triple_block import find_last_clean_triple_block


def parse_model_output(full_content, original_text):
    """Return the final complete triple block or a failure preserving the raw response."""
    if not isinstance(full_content, str):
        return dict(text=original_text, error='Empty model response', raw_output=full_content)
    span = find_last_clean_triple_block(full_content)
    if span is None:
        return dict(text=original_text, error='No complete triple block', raw_output=full_content)
    return dict(text=original_text, facts=full_content[span[0]:span[1]])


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
        """Request one greedy completion; reject token-limit truncation and API errors."""
        prompt = self.tokenizer.apply_chat_template(
            [{'role': 'system', 'content': SYSTEM},
             {'role': 'user', 'content': USER_TMPL.format(TEXT=text)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=self.think)
        payload = dict(model=self.model_name, prompt=prompt, temperature=0.0,
                       max_tokens=self.max_new_tokens, seed=42)
        try:
            async with session.post(self.url, json=payload, headers=self.headers) as response:
                response.raise_for_status()
                result = await response.json()
            choice = result['choices'][0]
            if choice.get('finish_reason') != 'stop':
                return dict(text=text, error='Incomplete completion',
                            finish_reason=choice.get('finish_reason'), raw_output=choice.get('text'))
            return parse_model_output(choice['text'], text)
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
        outputs = self.pipeline(prompt, max_new_tokens=4096, do_sample=False, return_full_text=False)
        return parse_model_output(outputs[0]['generated_text'], text)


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
