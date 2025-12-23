import random
import torch
from torch.utils.data import Dataset

class BPRDataset(Dataset):
    def __init__(self, ratings, num_items):
        self.users = ratings["userId"].values
        self.items = ratings["movieId"].values
        self.num_items = num_items

        self.user_pos = {}
        for u, i in zip(self.users, self.items):
            self.user_pos.setdefault(u, set()).add(i)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        u = self.users[idx]
        pos = self.items[idx]
        neg = random.randint(0, self.num_items - 1)
        while neg in self.user_pos[u]:
            neg = random.randint(0, self.num_items - 1)
        return u, pos, neg
