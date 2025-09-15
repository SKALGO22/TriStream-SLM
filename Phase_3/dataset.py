import logging
import random
from pathlib import Path
import re

import torch
from torch.utils.data import IterableDataset
from transformers import PreTrainedTokenizerFast

class MultilingualIterableDataset(IterableDataset):
    """
    Streams and tokenizes text from multiple local language files on the fly,
    applying oversampling. Optimized for multi-worker data loading.
    """
    def __init__(self, tokenizer: PreTrainedTokenizerFast, file_paths: dict, block_size: int, probabilities: list, is_validation=False):
        self.tokenizer = tokenizer
        self.file_paths = file_paths
        self.block_size = block_size
        self.probabilities = probabilities
        self.is_validation = is_validation
        self.seed = 42

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        
        if worker_info is not None:
            self.seed = self.seed + worker_info.id
        
        random.seed(self.seed)

        language_files = {lang: open(path, 'r', encoding='utf-8') for lang, path in self.file_paths.items()}
        file_iters = {lang: iter(f) for lang, f in language_files.items()}
        languages = list(self.file_paths.keys())
        
        buffer = []
        
        while True:
            lang = random.choices(languages, weights=self.probabilities, k=1)[0]
            
            try:
                line = next(file_iters[lang]).strip()
            except StopIteration:
                if not self.is_validation:
                    language_files[lang].seek(0)
                    file_iters[lang] = iter(language_files[lang])
                    line = next(file_iters[lang]).strip()
                else:
                    break 

            if not line:
                continue

            token_ids = self.tokenizer.encode(line)
            buffer.extend(token_ids)

            while len(buffer) >= self.block_size:
                chunk = buffer[:self.block_size]
                buffer = buffer[self.block_size:]
                yield {"input_ids": torch.tensor(chunk), "labels": torch.tensor(chunk)}

        for f in language_files.values():
            f.close()
