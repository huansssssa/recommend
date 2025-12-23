import torch
import pandas as pd
from model import SocialRec

ratings = pd.read_csv("ml-latest-small/ratings.csv")
movies = pd.read_csv("ml-latest-small/movies.csv")

num_users = ratings.userId.max() + 1
num_items = ratings.movieId.max() + 1

model = SocialRec(num_users, num_items)
model.load_state_dict(torch.load("socialrec.pth"))
model.eval()

user_id = 1
user_emb = model.user_emb.weight[user_id]
scores = torch.matmul(model.item_emb.weight, user_emb)

rated = ratings[ratings.userId == user_id].movieId.values
scores[rated] = -1e9

topk = torch.topk(scores, 10).indices.tolist()

print(f"\nTop-10 Recommendations for User {user_id}:")
for i in topk:
    title = movies[movies.movieId == i].title.values
    if len(title) > 0:
        print("-", title[0])
