# run_eval.py
import torch
import numpy as np
from collections import defaultdict

from model import SocialRec
from recommend import recommend_topk
from evaluate import compute_mae_rmse, evaluate_topk

ckpt = torch.load("socialrec.pth", map_location="cpu")
print(ckpt["user_emb.weight"].shape)
print(ckpt["item_emb.weight"].shape)

############################################
# 1. 加载训练好的模型
############################################

device = "cuda" if torch.cuda.is_available() else "cpu"

num_users = 610      # ml-latest-small
num_items = 9724
embed_dim = 64

model = SocialRec(num_users, num_items, embed_dim)
model.load_state_dict(torch.load("socialrec.pth", map_location=device))
model.to(device)
model.eval()


############################################
# 2. 构造测试集 ground truth
############################################

# 假设你在划分数据时，已经有 test_data
# test_data: [(user, item, rating), ...]

test_data = np.load("test_data.npy", allow_pickle=True)

ground_truth = defaultdict(list)
true_ratings = []
pred_ratings = []

with torch.no_grad():
    for u, i, r in test_data:
        u = int(u)
        i = int(i)
        ground_truth[u].append(i)

        score = model.predict(
            torch.tensor([u]).to(device),
            torch.tensor([i]).to(device)
        ).item()

        true_ratings.append(r)
        pred_ratings.append(score)


############################################
# 3. 计算 MAE / RMSE
############################################

mae, rmse = compute_mae_rmse(true_ratings, pred_ratings)

print("===== Rating Prediction =====")
print(f"MAE  = {mae:.4f}")
print(f"RMSE = {rmse:.4f}")


############################################
# 4. 生成 Top-K 推荐结果
############################################

K = 10

recommendations = recommend_topk(
    model=model,
    train_user_items=np.load("train_user_items.npy", allow_pickle=True).item(),
    num_items=num_items,
    topk=K,
    device=device
)


############################################
# 5. 构造评价所需的辅助数据
############################################

# 5.1 物品嵌入
item_embeddings = {
    i: model.item_emb.weight[i].detach().cpu().numpy()
    for i in range(num_items)
}

# 5.2 物品流行度
item_popularity = defaultdict(int)
for u, items in np.load("train_user_items.npy", allow_pickle=True).item().items():
    for i in items:
        item_popularity[i] += 1

all_items = list(range(num_items))


############################################
# 6. Top-K 综合评价
############################################

results = evaluate_topk(
    recommendations=recommendations,
    ground_truth=ground_truth,
    item_embeddings=item_embeddings,
    item_popularity=item_popularity,
    all_items=all_items,
    k=K
)

print("\n===== Top-K Recommendation Evaluation =====")
for metric, value in results.items():
    print(f"{metric}: {value:.4f}")
