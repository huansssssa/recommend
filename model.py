import torch
import torch.nn as nn

class SocialRec(nn.Module):
    def __init__(self, num_users, num_items, emb_dim=64):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.item_emb = nn.Embedding(num_items, emb_dim)
        self.att = nn.Linear(emb_dim * 2, 1)

        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)

    def social_agg(self, user_emb, edges):
        src, dst = edges
        h_src = user_emb[src]
        h_dst = user_emb[dst]

        w = torch.sigmoid(
            self.att(torch.cat([h_src, h_dst], dim=1))
        )

        agg = torch.zeros_like(user_emb)
        agg.index_add_(0, dst, w * h_src)
        return agg

    def forward(self, u, p, n, social_edges):
        user = self.user_emb(u)
        pos = self.item_emb(p)
        neg = self.item_emb(n)

        social_emb = self.social_agg(self.user_emb.weight, social_edges)
        user = user + social_emb[u]

        pos_score = (user * pos).sum(dim=1)
        neg_score = (user * neg).sum(dim=1)
        return pos_score, neg_score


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
