import pickle
import os
import time
import logging

class LM(object):

    def __init__(self, cache_file):
        """Initialize the object and retain the supplied configuration."""
        self.cache_file = cache_file
        self.cache_dict = self.load_cache()
        self.model = None
        self.add_n = 0
        self.logger = logging.getLogger(self.__class__.__name__)

    def load_model(self):
        # load the model and put it as self.model
        """Load model."""
        raise NotImplementedError()

    def generate(self, prompt, sample_idx=0, max_sequence_length=2048, max_output_length=128):
        """Generate. Inputs: prompt, sample_idx, max_sequence_length, max_output_length."""
        prompt = prompt.strip() # it's important not to end with a whitespace
        cache_key = f"{prompt}_{sample_idx}"

        if cache_key in self.cache_dict:
            return self.cache_dict[cache_key]

        if self.model is None:
            self.load_model()
        if prompt.endswith(" True or False?\nAnswer:"):
            max_output_length=1
            generated = self._generate(prompt, max_sequence_length=max_sequence_length, max_output_length=max_output_length)
        else:
            generated = self._generate(prompt, max_sequence_length=max_sequence_length, max_output_length=max_output_length)

        self.logger.debug("Max out len: %s", max_output_length)
        self.logger.debug("Generated: %s", generated[0])
        self.cache_dict[cache_key] = generated
        self.add_n += 1
        return generated

    def save_cache(self):
        """Save cache."""
        if self.add_n == 0:
            return

        # load the latest cache first, since if there were other processes running in parallel, cache might have been updated
        for k, v in self.load_cache().items():
            self.cache_dict[k] = v

        with open(self.cache_file, "wb") as f:
            pickle.dump(self.cache_dict, f)

    def load_cache(self, allow_retry=True):
        """Load cache. Inputs: allow_retry."""
        if os.path.exists(self.cache_file):
            while True:
                try:
                    with open(self.cache_file, "rb") as f:
                        cache = pickle.load(f)
                    break
                except Exception as e:
                    if not allow_retry:
                        assert False
                    print(e)
                    print ("Pickle Error: Retry in 5sec...")
                    print(self.cache_file)
                    time.sleep(5)
        else:
            cache = {}
        return cache
