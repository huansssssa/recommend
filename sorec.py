import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict
from sklearn.model_selection import train_test_split
from evaluate import evaluate_model
from evaluate import social_rmse, social_alignment_score
# ===============================
# 1. Load MovieLens ratings
# ===============================
ratings = pd.read_csv("ml-latest-small/ratings.csv")
# ===============================
# Train / Test split
# ===============================

user_ids = ratings['userId'].unique()
movie_ids = ratings['movieId'].unique()

user2idx = {u: i for i, u in enumerate(user_ids)}
movie2idx = {m: i for i, m in enumerate(movie_ids)}

num_users = len(user2idx)
num_items = len(movie2idx)

ratings['u_idx'] = ratings['userId'].map(user2idx)
ratings['i_idx'] = ratings['movieId'].map(movie2idx)

train_df, test_df = train_test_split(
    ratings,
    test_size=0.2,
    random_state=42
)

R_train = np.zeros((num_users, num_items))

for row in train_df.itertuples():
    R_train[row.u_idx, row.i_idx] = row.rating

# ===============================
# 2. Build social matrix S
# ===============================
S = cosine_similarity(R_train)
np.fill_diagonal(S, 0)

TOP_K = 10
S_sparse = np.zeros_like(S)

for u in range(num_users):
    top_k_idx = np.argsort(S[u])[-TOP_K:]
    for v in top_k_idx:
        if S[u, v] > 0:
            S_sparse[u, v] = S[u, v]


class SoRec:
    def __init__(self, num_users, num_items, K=20,
                 lr=0.01, lambda_reg=0.05, lambda_s=0.1, epochs=50):
        self.K = K
        self.lr = lr
        self.lambda_reg = lambda_reg
        self.lambda_s = lambda_s
        self.epochs = epochs

        self.U = np.random.normal(0, 0.1, (num_users, K))
        self.V = np.random.normal(0, 0.1, (num_items, K))
        self.Z = np.random.normal(0, 0.1, (num_users, K))
    def train(self, R, S):
        print("Start training SoRec...")

        rating_pairs = np.argwhere(R > 0)
        social_pairs = np.argwhere(S > 0)

        for epoch in range(self.epochs):
            np.random.shuffle(rating_pairs)
            np.random.shuffle(social_pairs)

            loss = 0

            # ===== rating loss =====
            for u, i in rating_pairs:
                r_ui = R[u, i]
                pred = self.U[u] @ self.V[i]
                err = r_ui - pred

                loss += err ** 2

                self.U[u] += self.lr * (err * self.V[i] - self.lambda_reg * self.U[u])
                self.V[i] += self.lr * (err * self.U[u] - self.lambda_reg * self.V[i])

            # ===== social loss =====
            for u, v in social_pairs:
                s_uv = S[u, v]
                pred = self.U[u] @ self.Z[v]
                err = s_uv - pred

                loss += self.lambda_s * err ** 2

                self.U[u] += self.lr * self.lambda_s * (err * self.Z[v] - self.lambda_reg * self.U[u])
                self.Z[v] += self.lr * self.lambda_s * (err * self.U[u] - self.lambda_reg * self.Z[v])

            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}/{self.epochs}, Loss: {loss:.4f}")
    def recommend(self, user_idx, R, top_n=10):
        scores = self.U[user_idx] @ self.V.T
        scores[R[user_idx] > 0] = -np.inf
        return np.argsort(scores)[-top_n:][::-1]
    def predict(self, u, i):
        return self.U[u] @ self.V[i]


def evaluate(model, test_df):
    preds = []
    trues = []

    for row in test_df.itertuples():
        u = row.u_idx
        i = row.i_idx
        r_true = row.rating

        r_pred = model.predict(u, i)

        preds.append(r_pred)
        trues.append(r_true)

    preds = np.array(preds)
    trues = np.array(trues)

    rmse = np.sqrt(np.mean((preds - trues) ** 2))
    mae = np.mean(np.abs(preds - trues))

    return rmse, mae



# ===============================
# Run SoRec
# ===============================
model = SoRec(num_users, num_items, K=20, epochs=50)
model.train(R_train, S_sparse)
# ===============================
# Recommend movies for User 1
# ===============================
idx2movie = {i: m for m, i in movie2idx.items()}

user_id = 1
user_idx = user2idx[user_id]

rec_items = model.recommend(user_idx, R_train, top_n=10)

##print(f"Top-10 Recommendations for User {user_id}:")
"""for i in rec_items:
    print(idx2movie[i])
rmse, mae = evaluate(model, test_df)

print(f"Test RMSE: {rmse:.4f}")
print(f"Test MAE : {mae:.4f}")

# 假设 model 是 MF 或 SoRec 模型，R_train 是训练矩阵，test_df 是测试集
metrics = evaluate_model(model, test_df, R_train=R_train, top_k_list=[5,10])
for k,v in metrics.items():
    print(f"{k}: {v:.4f}")"""
metrics = evaluate_model(model, test_df, R_train=R_train, top_k_list=[5,10])

# 打印所有指标
for k, v in metrics.items():
    print(f"{k}: {v:.4f}")

# 假设你已经训练好了 SoRec 模型
# model.U -> 用户评分嵌入矩阵
# model.Z -> 用户社交嵌入矩阵

U = model.U
Z = model.Z

# 构建社交边列表
# 如果社交矩阵 S 是稀疏矩阵，可以这样生成
S_pairs = []
S_values = []
for u in range(S.shape[0]):
    for v in range(S.shape[1]):
        if S[u,v] != 0:
            S_pairs.append((u,v))
            S_values.append(S[u,v])

# 计算指标
social_rmse_val = social_rmse(U, Z, S_pairs, S_values)
alignment_score = social_alignment_score(U, Z)

print(f"Social Reconstruction RMSE: {social_rmse_val:.4f}")
print(f"Social Alignment Score: {alignment_score:.4f}")
