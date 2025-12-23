import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
ratings = pd.read_csv("ml-latest-small/ratings.csv")

user_ids = ratings['userId'].unique()
movie_ids = ratings['movieId'].unique()

user2idx = {u: i for i, u in enumerate(user_ids)}
movie2idx = {m: i for i, m in enumerate(movie_ids)}

ratings['u_idx'] = ratings['userId'].map(user2idx)
ratings['i_idx'] = ratings['movieId'].map(movie2idx)

num_users = len(user2idx)
num_items = len(movie2idx)
train_df, test_df = train_test_split(
    ratings,
    test_size=0.2,
    random_state=42
)
R_train = np.zeros((num_users, num_items))

for row in train_df.itertuples():
    R_train[row.u_idx, row.i_idx] = row.rating
class MatrixFactorization:
    def __init__(self, num_users, num_items,
                 K=20, lr=0.01, lambda_reg=0.05, epochs=30):

        self.K = K
        self.lr = lr
        self.lambda_reg = lambda_reg
        self.epochs = epochs

        self.U = np.random.normal(0, 0.1, (num_users, K))
        self.V = np.random.normal(0, 0.1, (num_items, K))

    def train(self, train_df):
        print("Start training MF...")

        for epoch in range(self.epochs):
            loss = 0.0

            for row in train_df.itertuples():
                u = row.u_idx
                i = row.i_idx
                r_ui = row.rating

                pred = self.U[u] @ self.V[i]
                err = r_ui - pred

                loss += err ** 2

                self.U[u] += self.lr * (err * self.V[i] - self.lambda_reg * self.U[u])
                self.V[i] += self.lr * (err * self.U[u] - self.lambda_reg * self.V[i])

            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}/{self.epochs}, Loss: {loss:.4f}")

    def predict(self, u, i):
        return self.U[u] @ self.V[i]

    def recommend(self, user_idx, R_train, top_n=10):
        scores = self.U[user_idx] @ self.V.T
        scores[R_train[user_idx] > 0] = -np.inf
        return np.argsort(scores)[-top_n:][::-1]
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
model = MatrixFactorization(
    num_users=num_users,
    num_items=num_items,
    K=20,
    lr=0.01,
    lambda_reg=0.05,
    epochs=30
)

model.train(train_df)

rmse, mae = evaluate(model, test_df)
print(f"MF Test RMSE: {rmse:.4f}")
print(f"MF Test MAE : {mae:.4f}")
# 推荐示例
user_id = 1
user_idx = user2idx[user_id]

rec_items = model.recommend(user_idx, R_train, top_n=10)
print(f"Top-10 MF Recommendations for User {user_id}:")
print(rec_items)
