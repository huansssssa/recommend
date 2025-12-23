import torch
import pandas as pd
from dataset import BPRDataset
from model import SocialRec
from torch.utils.data import DataLoader
import torch.optim as optim

# train.py（开头）
ratings = pd.read_csv("ml-latest-small/ratings_mapped.csv")
num_users = ratings.userId.max() + 1   # 现在是 ~610
num_items = ratings.movieId.max() + 1  # 现在是 ~9724
social = pd.read_csv("ml-latest-small/social_edges.csv")


dataset = BPRDataset(ratings, num_items)
loader = DataLoader(dataset, batch_size=1024, shuffle=True)

edge_index = torch.tensor(
    [social.u.values, social.v.values], dtype=torch.long
)

model = SocialRec(num_users, num_items)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

def bpr_loss(pos, neg):
    return -torch.mean(torch.log(torch.sigmoid(pos - neg)))

for epoch in range(20):
    total = 0
    for u, p, n in loader:
        pos, neg = model(u, p, n, edge_index)
        loss = bpr_loss(pos, neg)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total += loss.item()

    print(f"Epoch {epoch+1}, Loss={total:.4f}")

torch.save(model.state_dict(), "socialrec.pth")
