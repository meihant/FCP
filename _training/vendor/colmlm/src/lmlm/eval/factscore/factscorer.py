"""FActScore scorer (retrieval + API LM path only).

Adapted from FActScore (https://github.com/shmsw25/FActScore), MIT License. See NOTICE.

Changes vs upstream:
  - The local-LLaMA (CLM) and non-parametric (NPM) paths are removed; scoring always
    uses retrieval + an API chat model (``APICompletionModel``).
  - Atomic-fact generation and verification share the same provider/model config,
    selectable between OpenAI and Google Gemini, with ``thinking_level`` /
    ``reasoning_effort`` / ``service_tier=flex`` knobs.
  - Per-(provider, model) cache filenames avoid cross-model cache contamination.

Run as a module (pyrallis CLI; bool flags take a value, e.g. --use_flex true):
    python -m lmlm.eval.factscore.factscorer \\
        --input_path <fs_input.jsonl> --data_dir <dir> --cache_dir <dir> \\
        --provider gemini --openai_model gemini-2.5-flash --use_flex true --reasoning_effort low
"""

import json
import logging
import os
import re
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pyrallis
from tqdm import tqdm

from lmlm.eval.factscore.abstain_detection import is_response_abstained
from lmlm.eval.factscore.api_lm import APICompletionModel
from lmlm.eval.factscore.atomic_facts import AtomicFactGenerator
from lmlm.eval.factscore.retrieval import DocDB, Retrieval


def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", s)


class FactScorer(object):

    def __init__(self,
                 model_name="retrieval+ChatGPT",
                 data_dir=".cache/factscore",
                 cache_dir=".cache/factscore",
                 provider="openai",
                 api_model="gpt-4o-mini",
                 openai_key="",
                 api_key=None,
                 base_url=None,
                 temperature=0.7,
                 seed=None,
                 thinking_level=None,
                 reasoning_effort=None,
                 use_flex=False,
                 max_completion_tokens=8192,
                 max_concurrency=128,
                 max_rpm=None,
                 retrieval_type="gtr-t5-large",
                 cost_estimate="consider_cache",
                 abstain_detection_type=None,
                 batch_size=256):
        assert "retrieval" in model_name, \
            f"only the retrieval + API-LM path is supported, got model_name={model_name!r}"
        self.model_name = model_name

        self.db = {}
        self.retrieval = {}
        self.batch_size = batch_size  # batch size for retrieval
        self.abstain_detection_type = abstain_detection_type

        self.data_dir = data_dir
        self.cache_dir = cache_dir
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)

        self.retrieval_type = retrieval_type
        self.af_generator = None
        self.cost_estimate = cost_estimate

        # Config shared by the atomic-fact generator and the verifier.
        self._lm_kwargs = dict(
            provider=provider,
            api_key=api_key,
            key_path=openai_key or None,
            base_url=base_url,
            temperature=temperature,
            seed=seed,
            thinking_level=thinking_level,
            reasoning_effort=reasoning_effort,
            use_flex=use_flex,
            max_completion_tokens=max_completion_tokens,
            max_concurrency=max_concurrency,
            max_rpm=max_rpm,
        )
        self.api_model = api_model
        self._cache_tag = f"{provider}.{_safe_name(api_model)}"

        self.lm = APICompletionModel(
            api_model,
            cache_file=os.path.join(cache_dir, f"verify.{self._cache_tag}.pkl"),
            **self._lm_kwargs,
        )

    def save_cache(self):
        if self.lm:
            self.lm.save_cache()
        for k, v in self.retrieval.items():
            v.save_cache()

    def register_knowledge_source(self, name="enwiki-20230401", db_path=None, data_path=None):
        assert name not in self.retrieval, f"{name} already registered"
        if db_path is None:
            db_path = os.path.join(self.data_dir, f"{name}.db")

        if data_path is None:
            data_path = os.path.join(self.data_dir, f"{name}.jsonl")

        cache_path = os.path.join(self.cache_dir, f"retrieval-{name}.json")
        embed_cache_path = os.path.join(self.cache_dir, f"retrieval-{name}.pkl")

        self.db[name] = DocDB(db_path=db_path, data_path=data_path)
        self.retrieval[name] = Retrieval(self.db[name], cache_path, embed_cache_path,
                                         retrieval_type=self.retrieval_type, batch_size=self.batch_size)

    def print_cost_estimates(self, total_words, task):
        # Number of tokens are roughly 4/3 of the number of words.
        total_tokens = total_words * 4.0 / 3
        logging.critical("Estimated API usage for %s: %d words (~%d tokens). "
                         "Actual cost depends on the provider/model." % (task, total_words, total_tokens))

    def get_score(self,
                  topics,
                  generations,
                  gamma=10,
                  atomic_facts=None,
                  knowledge_source=None,
                  verbose=False):
        if knowledge_source is None:
            # use the default knowledge source
            knowledge_source = "enwiki-20230401"

        if knowledge_source not in self.retrieval:
            self.register_knowledge_source(knowledge_source)

        if type(topics)==type(generations)==str:
            topics = [topics]
            generations = [generations]
        else:
            assert type(topics)==type(generations)==list, "`topics` and `generations` should be lists."
            assert len(topics)==len(generations), "`topics` and `generations` should have the same length"

        if atomic_facts is not None:
            assert len(topics)==len(atomic_facts), "`topics` and `atomic_facts` should have the same length"
        else:
            if self.af_generator is None:
                af_lm = APICompletionModel(
                    self.api_model,
                    cache_file=os.path.join(self.cache_dir, f"atomic_facts.{self._cache_tag}.pkl"),
                    **self._lm_kwargs,
                )
                self.af_generator = AtomicFactGenerator(
                    demon_dir=os.path.join(self.data_dir, "demos"),
                    lm=af_lm,
                )

            # estimate the total cost of atomic fact generation
            total_words = 0
            for gen in generations:
                total_words += self.af_generator.run(gen, cost_estimate=self.cost_estimate)

            self.print_cost_estimates(total_words, task="atomic fact generation")

            # Pre-warm the atomic-fact LM cache across ALL documents in one concurrent
            # pass, so the per-document loop below is cache-only. This turns thousands of
            # small per-document batches into a single large parallel batch (big win for
            # high-latency judges).
            af_prompts = [p for gen in generations for p in self.af_generator.collect_prompts(gen)]
            logging.critical("Pre-warming atomic-fact cache: %d prompts across %d docs (max_concurrency=%d)"
                             % (len(af_prompts), len(generations), self.af_generator.openai_lm.max_concurrency))
            self.af_generator.openai_lm.generate_many(af_prompts)

            if verbose:
                topics = tqdm(topics)

            atomic_facts = []
            for topic, gen in zip(topics, generations):
                # optionally, first detect if the response is abstained
                response_abstained = is_response_abstained(gen, self.abstain_detection_type)
                if response_abstained:
                    atomic_facts.append(None)
                    continue
                # continue only when the response is not abstained
                curr_afs, _ = self.af_generator.run(gen)
                curr_afs = [fact for _, facts in curr_afs for fact in facts]
                if len(curr_afs)==0:
                    atomic_facts.append(None)
                else:
                    atomic_facts.append(curr_afs)
                if len(atomic_facts) % 10 == 0:
                    self.af_generator.save_cache()

            assert len(atomic_facts)==len(topics)
            self.af_generator.save_cache()

        respond_ratio = np.mean([facts is not None for facts in atomic_facts])

        # estimate the total cost of response verification
        total_words = 0
        for topic, generation, facts in zip(topics, generations, atomic_facts):
            if facts is not None:
                total_words += self._get_score(topic, generation, facts, knowledge_source, cost_estimate=self.cost_estimate)

        self.print_cost_estimates(total_words, task="factscore evaluation")

        # Pre-warm the verification LM cache across ALL documents in one concurrent pass.
        if self.lm is not None:
            verify_prompts = [self._build_verify_prompt(topic, atom.strip(), knowledge_source)
                              for topic, generation, facts in zip(topics, generations, atomic_facts)
                              if facts is not None for atom in facts]
            logging.critical("Pre-warming verification cache: %d prompts across %d docs (max_concurrency=%d)"
                             % (len(verify_prompts), len(topics), self.lm.max_concurrency))
            self.lm.generate_many(verify_prompts)

        if verbose:
            topics = tqdm(topics)

        scores = []
        init_scores = []
        decisions = []
        for topic, generation, facts in zip(topics, generations, atomic_facts):
            if facts is None:
                decisions.append(None)
            else:
                decision = self._get_score(topic, generation, facts, knowledge_source)
                score = np.mean([d["is_supported"] for d in decision])

                if gamma:
                    init_scores.append(score)
                    penalty = 1.0 if len(facts)>gamma else np.exp(1-gamma/len(facts))
                    score = penalty * score

                decisions.append(decision)
                scores.append(score)
                if len(scores) % 10 == 0:
                    self.save_cache()

        self.save_cache()

        out = {"score": np.mean(scores),
               "respond_ratio": respond_ratio,
               "decisions": decisions,
               "num_facts_per_response": np.mean([len(d) for d in decisions if d is not None])}

        if gamma:
            out["init_score"] = np.mean(init_scores)

        return out

    def _build_verify_prompt(self, topic, atom, knowledge_source):
        passages = self.retrieval[knowledge_source].get_passages(topic, atom, k=5)
        definition = "Answer the question about {} based on the given context.\n\n".format(topic)
        context = ""
        for psg in reversed(passages):
            context += "Title: {}\nText: {}\n\n".format(psg["title"], psg["text"].replace("<s>", "").replace("</s>", ""))
        definition += context.strip()
        if not definition[-1] in string.punctuation:
            definition += "."
        return "{}\n\nInput: {} True or False?\nOutput:".format(definition.strip(), atom.strip())

    @staticmethod
    def _is_supported(generated_answer):
        generated_answer = generated_answer.lower()
        if not generated_answer.strip():
            # Empty/failed verification (e.g. thinking exhausted the token budget).
            # Don't let this silently count as a supported fact.
            return False
        if "true" in generated_answer or "false" in generated_answer:
            if "true" in generated_answer and "false" not in generated_answer:
                return True
            elif "false" in generated_answer and "true" not in generated_answer:
                return False
            else:
                return generated_answer.index("true") > generated_answer.index("false")
        return all(keyword not in generated_answer.translate(str.maketrans("", "", string.punctuation)).split()
                   for keyword in ["not", "cannot", "unknown", "information"])

    def _get_score(self, topic, generation, atomic_facts, knowledge_source, cost_estimate=None):
        atoms = [atom.strip() for atom in atomic_facts]
        if not self.lm:
            return [{"atom": atom, "is_supported": True} for atom in atoms]

        # Build the verification prompt for each atom (retrieval is local/cached).
        prompts = [self._build_verify_prompt(topic, atom, knowledge_source) for atom in atoms]

        if cost_estimate:
            total_words = 0
            for prompt in prompts:
                if cost_estimate == "consider_cache" and (prompt.strip() + "_0") not in self.lm.cache_dict:
                    total_words += len(prompt.split())
                elif cost_estimate == "ignore_cache":
                    total_words += len(prompt.split())
            return total_words

        # Verify all atoms of this document concurrently (flex-friendly).
        outputs = self.lm.generate_many(prompts)
        return [{"atom": atom, "is_supported": self._is_supported(output[0])}
                for atom, output in zip(atoms, outputs)]


@dataclass
class FactScorerConfig:
    input_path: Path
    # FactScorer mode; must contain 'retrieval' (kept for back-compat).
    model_name: str = "retrieval+ChatGPT"
    gamma: int = 10  # length-penalty hyperparameter

    # --- API model / provider configuration ---
    provider: str = "openai"  # "openai" or "gemini"
    # API model id for the selected provider (e.g. gpt-4o-mini or gemini-2.5-flash).
    openai_model: str = "gpt-4o-mini"
    # Path to a file containing the API key (back-compat); empty → use env var.
    openai_key: str = ""
    api_key: Optional[str] = None  # explicit API key value (overrides openai_key/env)
    base_url: Optional[str] = None  # override the API base URL
    temperature: float = 0.7
    seed: Optional[int] = None  # fixed sampling seed for reproducibility (native Gemini / OpenAI)
    thinking_level: Optional[str] = None  # gemini-3 native thinking (minimal/low/medium/high)
    reasoning_effort: Optional[str] = None  # works for both providers
    use_flex: bool = False  # cheaper, higher-latency flex service tier
    # Completion-token cap (must accommodate thinking tokens for reasoning models).
    max_completion_tokens: int = 8192
    max_concurrency: int = 128  # max in-flight judge requests (asyncio); throughput plateaus ~here
    max_rpm: Optional[int] = None  # requests/min cap; None → from model_to_per_minute_rate
    retrieval_type: str = "gtr-t5-large"  # "gtr-t5-large" (dense) or "bm25"

    data_dir: str = ".cache/factscore"
    cache_dir: str = ".cache/factscore"
    knowledge_source: Optional[str] = None

    cost_estimate: str = "consider_cache"  # "consider_cache" or "ignore_cache"
    abstain_detection_type: Optional[str] = None  # "perplexity_ai" | "generic" | "none"
    use_atomic_facts: bool = False
    verbose: bool = False  # print the progress bar
    print_rate_limit_error: bool = False
    n_samples: Optional[int] = None


@pyrallis.wrap()
def main(config: FactScorerConfig) -> None:
    logging.basicConfig(format='%(asctime)s - %(name)s - %(message)s',
                        datefmt='%m/%d/%Y %H:%M:%S',
                        level=logging.ERROR if config.print_rate_limit_error else logging.CRITICAL)

    fs = FactScorer(model_name=config.model_name,
                    data_dir=config.data_dir,
                    cache_dir=config.cache_dir,
                    provider=config.provider,
                    api_model=config.openai_model,
                    openai_key=config.openai_key,
                    api_key=config.api_key,
                    base_url=config.base_url,
                    temperature=config.temperature,
                    seed=config.seed,
                    thinking_level=config.thinking_level,
                    reasoning_effort=config.reasoning_effort,
                    use_flex=config.use_flex,
                    max_completion_tokens=config.max_completion_tokens,
                    max_concurrency=config.max_concurrency,
                    max_rpm=config.max_rpm,
                    retrieval_type=config.retrieval_type,
                    cost_estimate=config.cost_estimate,
                    abstain_detection_type=config.abstain_detection_type)

    tot = 0
    topics, generations, atomic_facts = [], [], []
    with open(config.input_path) as f:
        for line in f:
            dp = json.loads(line)
            tot += 1
            if config.use_atomic_facts:
                assert "annotations" in dp, "You can specify `use_atomic_facts` only when atomic facts are available in the input data already."
                if dp["annotations"] is None:
                    continue
                topics.append(dp["topic"])
                generations.append(dp["output"])
                atomic_facts.append([atom["text"] for sent in dp["annotations"] for atom in sent["model-atomic-facts"]])
            else:
                topics.append(dp["topic"])
                generations.append(dp["output"])
            if config.n_samples is not None and tot==config.n_samples:
                break
    out = fs.get_score(topics=topics,
                       generations=generations,
                       gamma=config.gamma,
                       atomic_facts=atomic_facts if config.use_atomic_facts else None,
                       knowledge_source=config.knowledge_source,
                       verbose=config.verbose)
    logging.critical("FActScore = %.1f%%" % (100*out["score"]))
    if "init_score" in out:
        logging.critical("FActScore w/o length penalty = %.1f%%" % (100*out["init_score"]))
    logging.critical("Respond ratio = %.1f%%" % (100*out["respond_ratio"]))
    logging.critical("# Atomic facts per valid response = %.1f" % (out["num_facts_per_response"]))

    # Save out as a json file
    output_path = config.input_path.with_name(config.input_path.name.replace(".jsonl", "_factscore_output.json"))
    with open(output_path, 'w') as f:
        f.write(json.dumps(out) + "\n")


if __name__ == '__main__':
    main()
