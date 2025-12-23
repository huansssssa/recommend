import numpy as np


# ===============================
# 1️⃣ 评分预测指标
# ===============================
def rmse(preds, truths):
    """Root Mean Square Error"""
    preds = np.array(preds)
    truths = np.array(truths)
    return np.sqrt(np.mean((preds - truths) ** 2))


def mae(preds, truths):
    """Mean Absolute Error"""
    preds = np.array(preds)
    truths = np.array(truths)
    return np.mean(np.abs(preds - truths))


def bias(preds, truths):
    """Mean Error / Bias"""
    preds = np.array(preds)
    truths = np.array(truths)
    return np.mean(preds - truths)


# ===============================
# 2️⃣ Top-K 推荐指标
# ===============================
def precision_at_k(recommended_items, relevant_items, k):
    """Precision@K for a single user"""
    recommended_k = recommended_items[:k]
    hits = len(set(recommended_k) & set(relevant_items))
    return hits / k


def recall_at_k(recommended_items, relevant_items, k):
    """Recall@K for a single user"""
    recommended_k = recommended_items[:k]
    hits = len(set(recommended_k) & set(relevant_items))
    return hits / len(relevant_items) if len(relevant_items) > 0 else 0.0


def ndcg_at_k(recommended_items, relevant_items, k):
    """NDCG@K for a single user"""
    recommended_k = recommended_items[:k]
    dcg = 0.0
    for idx, item in enumerate(recommended_k):
        if item in relevant_items:
            rel = 1  # binary relevance
            dcg += (2 ** rel - 1) / np.log2(idx + 2)  # idx + 1 -> rank, +1 for log2
    # Ideal DCG
    ideal_rel_count = min(len(relevant_items), k)
    idcg = sum((2 ** 1 - 1) / np.log2(i + 2) for i in range(ideal_rel_count))
    return dcg / idcg if idcg > 0 else 0.0


# ===============================
# 3️⃣ 社交重建指标（SoRec）
# ===============================
def social_rmse(U, Z, S_pairs, S_values):
    """
    Compute RMSE for social reconstruction
    U: user rating embeddings, shape (num_users, K)
    Z: user social embeddings, shape (num_users, K)
    S_pairs: list of (u,v) tuples representing edges in social matrix
    S_values: corresponding values in social matrix
    """
    errors = []
    for (u, v), s_uv in zip(S_pairs, S_values):
        s_hat = np.dot(U[u], Z[v])
        errors.append((s_hat - s_uv) ** 2)
    return np.sqrt(np.mean(errors))


# ===============================
# 4️⃣ 综合计算函数
# ===============================
def evaluate_model(model, test_df, R_train=None, top_k_list=[5, 10]):
    """
    Evaluate a model on multiple metrics
    model: object with model.predict(u,i) and model.recommend(u, R_train, top_n)
    test_df: pandas DataFrame with u_idx, i_idx, rating
    R_train: training rating matrix (for recommendations)
    top_k_list: list of K values for top-K metrics
    """
    # 评分预测指标
    preds, truths = [], []
    for row in test_df.itertuples():
        preds.append(model.predict(row.u_idx, row.i_idx))
        truths.append(row.rating)

    metrics = {
        "RMSE": rmse(preds, truths),
        "MAE": mae(preds, truths),
        "Bias": bias(preds, truths)
    }

    # Top-K 指标
    if R_train is not None:
        users = test_df['u_idx'].unique()
        precision_results, recall_results, ndcg_results = {}, {}, {}
        for k in top_k_list:
            precision_k, recall_k, ndcg_k = [], [], []
            for u in users:
                recommended_items = model.recommend(u, R_train, top_n=max(top_k_list))
                relevant_items = test_df[test_df['u_idx'] == u]['i_idx'].tolist()
                precision_k.append(precision_at_k(recommended_items, relevant_items, k))
                recall_k.append(recall_at_k(recommended_items, relevant_items, k))
                ndcg_k.append(ndcg_at_k(recommended_items, relevant_items, k))
            precision_results[f'Precision@{k}'] = np.mean(precision_k)
            recall_results[f'Recall@{k}'] = np.mean(recall_k)
            ndcg_results[f'NDCG@{k}'] = np.mean(ndcg_k)
        metrics.update(precision_results)
        metrics.update(recall_results)
        metrics.update(ndcg_results)

    return metrics


import numpy as np


# ------------------------------
# 1️⃣ Social Reconstruction RMSE
# ------------------------------
def social_rmse(U, Z, S_pairs, S_values):
    """
    Compute RMSE for social reconstruction in SoRec.

    Parameters:
    - U: np.array, user rating embeddings (num_users, K)
    - Z: np.array, user social embeddings (num_users, K)
    - S_pairs: list of (u,v) tuples representing edges in social matrix
    - S_values: list/array of corresponding social strength values

    Returns:
    - rmse: float, social reconstruction error
    """
    errors = []
    for (u, v), s_uv in zip(S_pairs, S_values):
        s_hat = np.dot(U[u], Z[v])
        errors.append((s_hat - s_uv) ** 2)
    rmse = np.sqrt(np.mean(errors))
    return rmse


# ------------------------------
# 2️⃣ Social Alignment Score (创新)
# ------------------------------
def social_alignment_score(U, Z):
    """
    Compute Social Alignment Score: measures similarity between
    user rating embeddings and user social embeddings.

    Parameters:
    - U: np.array, user rating embeddings (num_users, K)
    - Z: np.array, user social embeddings (num_users, K)

    Returns:
    - score: float, alignment score between 0 and 1 (cosine similarity)
    """
    # Normalize embeddings
    U_norm = U / np.linalg.norm(U, axis=1, keepdims=True)
    Z_norm = Z / np.linalg.norm(Z, axis=1, keepdims=True)

    # Cosine similarity for each user
    sim = np.sum(U_norm * Z_norm, axis=1)  # element-wise dot
    score = np.mean(sim)  # average over all users
    return score
