"""Training/evaluation triple format and lazy Qwen3 extractor."""
SYSTEM = '\nYou are an information extraction system. Extract atomic factual triples from the passage.\n'
USER_TMPL = '\n# 1. Task\nExtract factual triples that are explicitly stated in the passage.\n\nDo not:\n- infer unstated facts\n- add outside knowledge\n\n# 2. Output Format\nOutput ONLY triples in this format:\n\n[Start]subject[Mid-SR]relation[Mid-RO]object[End]\n\nDo not output numbering, bullet points, introductions, or comments.\n\n# 3. Faithfulness\n- Every triple must be directly supported by the passage.\n- If the passage conflicts with real-world knowledge, follow the passage.\n\n# 4. Atomicity\n- Each triple must express exactly ONE independent fact.\n- Split sentences with multiple facts into multiple triples.\n- Split listed items into separate triples.\n- Subjects and objects must not contain "and" or "or".\n- If listed items share a modifier, repeat the modifier in every relevant triple.\n\nExample:\n"LLMs inherit inaccuracies and biases in training data."\n\nOutput:\n[Start]large language model[Mid-SR]inherits[Mid-RO]inaccuracies in training data[End]\n[Start]large language model[Mid-SR]inherits[Mid-RO]biases in training data[End]\n\n# 5. Subject Selection\n- Choose concise and central subjects.\n- Prefer subjects under 5 words when possible.\n- Reuse the same central subject across triples when appropriate.\n- Prefer the central entity as the subject rather than the object.\n\n# 6. Stand-alone Triples\n- Do not use pronouns such as "it" "they" "this" "these" or "those".\n- Replace pronouns with the specific entity or concept they refer to.\n- Keep important modifiers in subjects and objects.\n- Each triple should be understandable without reading the original passage.\n\n# 7. Normalization\n- Use natural English phrases with spaces for subjects and objects.\n- Use short snake_case relations.\n- Do not include commas inside subjects, relations, or objects.\n- Do not output duplicate triples.\n\nCanonical forms:\n- LLM -> large language model\n- GPT -> generative pre-trained transformer\n\n# 8. Special Cases\n## Negation\nUse negative relations such as lacks, does_not_have, does_not_change, or cannot.\n\nDo not put "no" or "not" inside subjects or objects.\n\nExample:\n"Chameleons don\'t change colors to match their surroundings."\n\nOutput:\n[Start]Chameleons[Mid-SR]does_not_change[Mid-RO]colors to match surroundings[End]\n\n## Conditions\nFor conditional facts, include the condition in the subject or object.\n\nExample:\n"If water reaches 100°C, it boils."\n\nOutput:\n[Start]water at 100°C[Mid-SR]undergoes[Mid-RO]boiling[End]\n\n## Category-level facts\nFor general facts about a class, use the class as the subject.\n\nExample:\n"All stars emit light."\n\nOutput:\n[Start]star[Mid-SR]emits[Mid-RO]light[End]\n\n## Examples and instances\nFor examples or specific instances, extract both the instance relation and the stated property.\n\nExample:\n"Some planets, like Mars, have ice."\n\nOutput:\n[Start]Mars[Mid-SR]instance_of[Mid-RO]planet[End]\n[Start]Mars[Mid-SR]has[Mid-RO]ice[End]\n\n# 9. Full Examples\n\nInput:\n"LLMs, such as GPT, are powerful tools developed by OpenAI. They can generate text and code."\n\nOutput:\n[Start]generative pre-trained transformer[Mid-SR]instance_of[Mid-RO]large language model[End]\n[Start]large language model[Mid-SR]is_a[Mid-RO]powerful tool[End]\n[Start]large language model[Mid-SR]developed_by[Mid-RO]OpenAI[End]\n[Start]large language model[Mid-SR]can_generate[Mid-RO]text[End]\n[Start]large language model[Mid-SR]can_generate[Mid-RO]code[End]\n\nInput:\n"Smartphones use lithium-ion batteries and OLED displays that are manufactured in specialized factories."\n\nOutput:\n[Start]smartphone[Mid-SR]uses[Mid-RO]lithium-ion battery[End]\n[Start]smartphone[Mid-SR]uses[Mid-RO]OLED display[End]\n[Start]lithium-ion battery[Mid-SR]manufactured_in[Mid-RO]specialized factory[End]\n[Start]OLED display[Mid-SR]manufactured_in[Mid-RO]specialized factory[End]\n\nInput:\n"Average life span in the wild: 12 years\nSize: 21 in (50 cm)\nWeight: 14.4 oz (408 g)\nDid you know? Chameleons don\'t change colors to match their surroundings."\n\nOutput:\n[Start]Chameleons[Mid-SR]has_average_life_span[Mid-RO]12 years in the wild[End]\n[Start]Chameleons[Mid-SR]has_size[Mid-RO]21 in (50 cm)[End]\n[Start]Chameleons[Mid-SR]has_weight[Mid-RO]14.4 oz (408 g)[End]\n[Start]Chameleons[Mid-SR]does_not_change[Mid-RO]colors to match surroundings[End]\n\n# Passage\n<<<\n{TEXT}\n>>>\n'

import re

TRIPLE_LINE_PATTERN = re.compile(
    #r"\[Start\].*?\[Mid-SR\].*?\[Mid-RO\].*?\[End\]"
    r"^\s*\[Start\].*?\[Mid-SR\].*?\[Mid-RO\].*?\[End\]\s*$"
)

def find_last_clean_triple_block(text: str):
    """
    Match triples that occupy complete lines.
    Return the final contiguous triple block as (start, end) character offsets.
    """

    lines = text.splitlines(keepends=True)

    blocks = []
    current_block = []
    current_start = None
    offset = 0

    for line in lines:
        if TRIPLE_LINE_PATTERN.match(line):
            if not current_block:
                current_start = offset
            current_block.append(line)
        else:
            if current_block:
                blocks.append((current_start, offset))
                current_block = []
                current_start = None
        offset += len(line)

    if current_block:
        blocks.append((current_start, offset))

    if not blocks:
        return None
    start, end = blocks[-1]
    block = text[start:end]
    block = block.lstrip("\n\r").rstrip("\n\r")
    new_start = text.index(block, start)
    new_end = new_start + len(block)
    return new_start, new_end
    #return blocks[-1]

    #start, end = blocks[-1]

    #while start < end and text[start] in "\n\r":
    #    start += 1
    #while end > start and text[end - 1] in "\n\r":
    #    end -= 1

    #return start,end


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
        from transformers import AutoModelForCausalLM, AutoTokenizer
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
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        raw = self.tokenizer.decode(output[0, size:], skip_special_tokens=True)
        if output.shape[1] - size >= self.max_new_tokens and not raw.rstrip().endswith('[End]'):
            raise ValueError("Triple extraction was truncated; increase max_new_tokens")
        span = find_last_clean_triple_block(raw)
        if span is None:
            raise ValueError("Extractor returned no valid triple block")
        return normalize_triples(raw[span[0]:span[1]])
