"""Cached LM base class.

Adapted from FActScore (https://github.com/shmsw25/FActScore), MIT License.
See NOTICE. Kept faithful to upstream; only light cleanup.
"""

import os
import pickle
import time
from typing import Optional


class LM:
    def __init__(self, cache_file: Optional[str]):
        self.cache_file = cache_file
        self.cache_dict = self.load_cache()
        self.model = None
        self.add_n = 0

    def load_model(self):
        # load the model and put it as self.model
        raise NotImplementedError()

    def generate(self, prompt: str, sample_idx: int = 0,
                 max_sequence_length: int = 2048, max_output_length: int = 128):
        prompt = prompt.strip()  # it's important not to end with a whitespace
        cache_key = f"{prompt}_{sample_idx}"

        if cache_key in self.cache_dict:
            return self.cache_dict[cache_key]

        if self.model is None:
            self.load_model()

        if prompt.endswith(" True or False?\nAnswer:"):
            generated = self._generate(prompt, max_sequence_length=max_sequence_length, max_output_length=1)
        else:
            generated = self._generate(prompt, max_sequence_length=max_sequence_length,
                                       max_output_length=max_output_length)

        self.cache_dict[cache_key] = generated
        self.add_n += 1
        return generated

    def _generate(self, prompt, max_sequence_length=2048, max_output_length=128):
        raise NotImplementedError()

    def save_cache(self):
        if self.add_n == 0 or self.cache_file is None:
            return

        # load the latest cache first, since if there were other processes running
        # in parallel, the cache might have been updated
        for k, v in self.load_cache().items():
            self.cache_dict[k] = v

        with open(self.cache_file, "wb") as f:
            pickle.dump(self.cache_dict, f)

    def load_cache(self, allow_retry: bool = True) -> dict:
        if self.cache_file is not None and os.path.exists(self.cache_file):
            while True:
                try:
                    with open(self.cache_file, "rb") as f:
                        cache = pickle.load(f)
                    break
                except Exception:
                    if not allow_retry:
                        assert False
                    print("Pickle Error: Retry in 5sec...")
                    time.sleep(5)
        else:
            cache = {}
        return cache
