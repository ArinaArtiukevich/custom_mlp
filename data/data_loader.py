from typing import List, Tuple

import numpy as np


class DataLoader:
    def __init__(self, data: List[Tuple[np.ndarray, int]], batch_size: int = 32, shuffle: bool = True):
        self.data = data
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.n_samples = len(data)
        self.indices = np.arange(self.n_samples)
        self.current_idx = 0

    def __len__(self):
        return int(np.ceil(self.n_samples) // self.batch_size)

    def __iter__(self):
        self.current_idx = 0
        if self.shuffle:
            np.random.shuffle(self.indices)
        return self

    def __next__(self):
        if self.current_idx >= self.n_samples:
            raise StopIteration
        end_idx = min(self.current_idx + self.batch_size, self.n_samples)
        batch_indices = self.indices[self.current_idx:end_idx]
        batch_data = np.array([self.data[i][0] for i in batch_indices], dtype=np.float32)
        batch_labels = np.array([self.data[i][1] for i in batch_indices], dtype=np.int64)
        self.current_idx += self.batch_size
        return batch_data, batch_labels