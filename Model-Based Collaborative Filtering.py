import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import os
import random

# -------------------------- 1. 加载数据 --------------------------
data_dir = 'ml-latest-small'  # 修改为你的数据路径

ratings = pd.read_csv(os.path.join(data_dir, 'ratings.csv'))
movies_df = pd.read_csv(os.path.join(data_dir, 'movies.csv'))

print(f"用户数量: {ratings['userId'].nunique()}")
print(f"电影数量: {len(movies_df)}")
print(f"评分数量: {len(ratings)}")

# ID 映射
user_id_map = {uid: i for i, uid in enumerate(ratings['userId'].unique())}
movie_id_map = {mid: i for i, mid in enumerate(ratings['movieId'].unique())}

ratings['user_idx'] = ratings['userId'].map(user_id_map)
ratings['movie_idx'] = ratings['movieId'].map(movie_id_map)

# 备份 ratings（用于推荐阶段）
ratings_df = ratings.copy()

num_users = len(user_id_map)
num_movies = len(movie_id_map)

# -------------------------- 2. 数据集 --------------------------
train_df, test_df = train_test_split(
    ratings, test_size=0.2, random_state=42
)

class RatingDataset(Dataset):
    def __init__(self, df):
        self.user_idxs = torch.tensor(df['user_idx'].values, dtype=torch.long)
        self.movie_idxs = torch.tensor(df['movie_idx'].values, dtype=torch.long)
        self.ratings = torch.tensor(df['rating'].values, dtype=torch.float32)

    def __len__(self):
        return len(self.ratings)

    def __getitem__(self, idx):
        return (
            self.user_idxs[idx],
            self.movie_idxs[idx],
            self.ratings[idx]
        )

train_dataset = RatingDataset(train_df)
test_dataset = RatingDataset(test_df)

train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

# -------------------------- 3. 模型定义 --------------------------
class MatrixFactorization(nn.Module):
    def __init__(self, num_users, num_movies, emb_size=100):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, emb_size)
        self.movie_emb = nn.Embedding(num_movies, emb_size)
        self.user_bias = nn.Embedding(num_users, 1)
        self.movie_bias = nn.Embedding(num_movies, 1)
        self.global_bias = nn.Parameter(torch.tensor(3.5))

        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.movie_emb.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.movie_bias.weight)

    def forward(self, user_idxs, movie_idxs):
        u = self.user_emb(user_idxs)
        m = self.movie_emb(movie_idxs)
        dot = (u * m).sum(dim=1)
        return (
            dot
            + self.user_bias(user_idxs).squeeze()
            + self.movie_bias(movie_idxs).squeeze()
            + self.global_bias
        )

model = MatrixFactorization(num_users, num_movies)

optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-5)
criterion = nn.MSELoss()

# -------------------------- 4. 训练 --------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

epochs = 20
for epoch in range(epochs):
    model.train()
    total_loss = 0

    for user_idxs, movie_idxs, ratings_batch in train_loader:
        user_idxs = user_idxs.to(device)
        movie_idxs = movie_idxs.to(device)
        ratings_batch = ratings_batch.to(device)

        optimizer.zero_grad()
        preds = model(user_idxs, movie_idxs)
        loss = criterion(preds, ratings_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch + 1}, Train Loss: {total_loss / len(train_loader):.4f}")

# -------------------------- 5. 测试 --------------------------
model.eval()
preds_list, actuals_list = [], []

with torch.no_grad():
    for user_idxs, movie_idxs, ratings_batch in test_loader:
        user_idxs = user_idxs.to(device)
        movie_idxs = movie_idxs.to(device)
        ratings_batch = ratings_batch.to(device)

        preds = model(user_idxs, movie_idxs)
        preds_list.extend(preds.cpu().numpy())
        actuals_list.extend(ratings_batch.cpu().numpy())

rmse = np.sqrt(mean_squared_error(actuals_list, preds_list))
print(f"Test RMSE: {rmse:.4f}")

# -------------------------- 6. 推荐函数（安全版） --------------------------
def model_based_cf_recommendations(user_id, top_n=10):
    if user_id not in user_id_map:
        print("用户不存在，返回热门电影")
        popular = (
            ratings_df.groupby('movieId')['rating']
            .mean()
            .sort_values(ascending=False)
            .head(top_n)
        )
        return movies_df[movies_df['movieId'].isin(popular.index)][
            ['title', 'genres']
        ]

    model.eval()

    user_idx = torch.tensor(
        [user_id_map[user_id]], device=device
    )
    movie_idxs = torch.arange(num_movies, device=device)

    with torch.no_grad():
        user_idxs_rep = user_idx.repeat(num_movies)
        preds = model(user_idxs_rep, movie_idxs)
        preds = preds.cpu().numpy()

    # 排除已评分电影
    rated_movie_idxs = ratings_df[
        ratings_df['userId'] == user_id
    ]['movie_idx'].values

    preds[rated_movie_idxs] = -np.inf

    top_indices = np.argpartition(preds, -top_n)[-top_n:]
    top_indices = top_indices[np.argsort(preds[top_indices])[::-1]]

    inv_movie_map = {v: k for k, v in movie_id_map.items()}
    top_movie_ids = [inv_movie_map[i] for i in top_indices]

    recs = movies_df[
        movies_df['movieId'].isin(top_movie_ids)
    ].copy()

    recs = (
        recs.set_index('movieId')
        .loc[top_movie_ids]
        .reset_index()
    )

    recs['predicted_score'] = preds[top_indices]

    return recs[['title', 'genres', 'predicted_score']]

# -------------------------- 7. 示例 --------------------------
print("\n=== 模型训练完成 ===")
print(f"Test RMSE: {rmse:.4f}")

sample_user = random.choice(list(user_id_map.keys()))
print(f"\n为用户 {sample_user} 推荐 Top 10 电影：")
print(model_based_cf_recommendations(sample_user, top_n=10))

print("\n为用户 1 推荐 Top 10 电影：")
print(model_based_cf_recommendations(1, top_n=10))
