"""Training triple format and lazy Qwen3 extractor."""
import re
from triples_extraction_pipeline.prompts import SYSTEM, USER_TMPL
from triples_extraction_pipeline.text2fact_high_recall import EXTRACTION_SAMPLING, parse_model_output

def normalize_triples(text):
    """Validate triple delimiters and return one canonical serialized triple per line."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("No factual triples were supplied or extracted")
    lines = [s.strip() for s in text.replace('[End]', '[End]\n').splitlines() if s.strip()]
    strict = re.compile(r'\[Start\]([^\[\]\n]+)\[Mid-SR\]([^\[\]\n]+)\[Mid-RO\]([^\[\]\n]+)\[End\]')
    for line in lines:
        match = strict.fullmatch(line)
        if match is None or not all(s.strip() for s in match.groups()):
            raise ValueError("Malformed factual triple: " + line[:120])
    return '\n'.join(lines)


class TripleExtractor:
    """Lazy Qwen3-8B extraction with the existing high-recall prompt/parser.

    Model weights are loaded only when context is provided. Pass model_kwargs
    (e.g. device_map='cpu') separately to control extractor placement.
    """
    def __init__(self, model_name_or_path="Qwen/Qwen3-8B", *, model_kwargs=None,
                 tokenizer_kwargs=None, max_input_length=8192, max_new_tokens=2048):
        """Initialize the object and retain the supplied configuration."""
        self.model_name_or_path = model_name_or_path
        self.model_kwargs = dict(model_kwargs or {"device_map": "auto", "torch_dtype": "auto"})
        self.tokenizer_kwargs = dict(tokenizer_kwargs or {})
        self.max_input_length = max_input_length
        self.max_new_tokens = max_new_tokens
        self.model = self.tokenizer = None

    def __call__(self, context):
        """Process the supplied input using the configured model and return the result."""
        if not isinstance(context, str) or not context.strip():
            raise ValueError("context must be a nonempty passage string")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
        if self.model is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path, **self.tokenizer_kwargs)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name_or_path, **self.model_kwargs).eval()
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": USER_TMPL.format(TEXT=context)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        size = inputs['input_ids'].shape[1]
        limit = getattr(self.model.config, 'max_position_embeddings', None)
        if size > self.max_input_length or (limit and size + self.max_new_tokens > limit):
            raise ValueError("Extractor context is too long; split into passages explicitly")
        inputs = inputs.to(self.model.get_input_embeddings().weight.device)
        set_seed(EXTRACTION_SAMPLING['seed'])
        sampling = {key: EXTRACTION_SAMPLING[key] for key in
                    ('temperature', 'top_p', 'top_k', 'min_p', 'repetition_penalty')}
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                         do_sample=True, **sampling)
        raw = self.tokenizer.decode(output[0, size:], skip_special_tokens=True)
        reason = 'length' if output.shape[1] - size >= self.max_new_tokens else 'stop'
        self.last_result = parse_model_output(raw, context, reason)
        if 'error' in self.last_result:
            raise ValueError(self.last_result['error'])
        return normalize_triples(self.last_result['facts'])
