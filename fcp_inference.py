"""Standard causal LM with explicit FCP preprocessing; no remote model code."""
from triple_extraction import TripleExtractor, normalize_triples


def facts_user_content(facts):
    """Serialize triples into the factual reconstruction instruction used in training."""
    return ("Reconstruct the original passage from the following factual triples.\n\n"
            "Requirements:\n"
            "1. Preserve all factual content expressed by the triples.\n"
            "2. Produce a fluent and coherent natural-language passage.\n"
            "3. Do not add facts that are not supported by the triples.\n"
            "4. Do not output the triples themselves.\n\n"
            "Factual triples:\n" + facts)


class FCPPipeline:
    def __init__(self, model, tokenizer, extractor=None):
        """Initialize the object and retain the supplied configuration."""
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.extractor = extractor if extractor is not None else TripleExtractor()

    @classmethod
    def from_pretrained(cls, model_name_or_path, *, extractor=None,
                        extractor_model="Qwen/Qwen3-8B", extractor_kwargs=None,
                        tokenizer_kwargs=None, revision=None, subfolder="", token=None,
                        **model_kwargs):
        """Load the tokenizer and causal language model from a Hub ID or local path."""
        from transformers import AutoModelForCausalLM, AutoTokenizer
        shared = dict(revision=revision, subfolder=subfolder, token=token)
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, **shared, **(tokenizer_kwargs or {}))
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, **shared, **model_kwargs)
        if extractor is None:
            extractor = TripleExtractor(extractor_model, **(extractor_kwargs or {}))
        return cls(model, tokenizer, extractor)

    def prepare_prompt(self, messages, *, context=None, triples=None, completion=None):
        """Build the training-compatible chat prefix and optional evidence continuation."""
        if not messages or any(m.get("role") not in {"system", "user", "assistant"}
                               or not isinstance(m.get("content"), str) for m in messages):
            raise ValueError("messages must contain text system/user/assistant messages")
        if messages[-1]["role"] != "user":
            raise ValueError("messages must end with a user message")
        if context is not None and triples is not None:
            raise ValueError("Pass context or triples, not both")
        if context is None and triples is None:
            if completion is not None:
                raise ValueError("completion requires context or triples")
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True), None
        # The published QA evaluation continues inside the reconstruction's
        # assistant turn. Extra chat turns would change that evaluated prefix.
        if len(messages) != 1:
            raise ValueError("FCP context mode supports one user question; use plain chat for history")
        facts = normalize_triples(self.extractor(context) if triples is None else triples)
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": facts_user_content(facts)}],
            tokenize=False, add_generation_prompt=True)
        if completion is None:
            completion = ("Answer the question using only the factual triples. Give only the short answer. "
                          "If the evidence is insufficient, answer exactly: I don't know the answer."
                          "\n\nQuestion: " + messages[0]["content"] + "\nAnswer:")
        if not isinstance(completion, str):
            raise ValueError("completion must be text")
        return prompt + completion, facts

    def __call__(self, messages, context=None, *, triples=None, completion=None,
                 return_details=False, **generation_kwargs):
        """Process the supplied input using the configured model and return the result."""
        import torch
        prompt, facts = self.prepare_prompt(messages, context=context, triples=triples,
                                            completion=completion)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        inputs = inputs.to(self.model.get_input_embeddings().weight.device)
        options = {"max_new_tokens": 128, "do_sample": False}
        # Stop at both training's end-of-turn token and the model EOS.
        eos = self.model.generation_config.eos_token_id
        stops = list(eos) if isinstance(eos, (list, tuple)) else ([] if eos is None else [eos])
        turn_end = self.tokenizer.get_vocab().get("<|im_end|>")
        if turn_end is not None and turn_end not in stops:
            stops.append(turn_end)
        if stops:
            pad = self.tokenizer.pad_token_id
            options.update(eos_token_id=stops, pad_token_id=stops[0] if pad is None else pad)
        options.update(generation_kwargs)
        if options.get("return_dict_in_generate"):
            raise ValueError("return_dict_in_generate is unsupported; use return_details=True")
        length = inputs["input_ids"].shape[1]
        limit = getattr(self.model.config, "max_position_embeddings", None)
        if limit and length + options["max_new_tokens"] > limit:
            raise ValueError("Prompt and generation exceed the model context window; shorten input")
        with torch.inference_mode():
            output = self.model.generate(**inputs, **options)
        answers = self.tokenizer.batch_decode(output[:, length:], skip_special_tokens=True)
        answer = answers[0].strip() if len(answers) == 1 else [s.strip() for s in answers]
        return {"text": answer, "triples": facts, "prompt": prompt} if return_details else answer
