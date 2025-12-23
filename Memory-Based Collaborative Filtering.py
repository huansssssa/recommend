import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os

# -------------------------- 1. 加载数据 --------------------------
# 请将路径修改为你的解压目录
data_dir = 'ml-latest-small'  # 例如 '/path/to/ml-latest-small'

ratings = pd.read_csv(os.path.join(data_dir, 'ratings.csv'))
movies = pd.read_csv(os.path.join(data_dir, 'movies.csv'))

print(f"用户数量: {ratings['userId'].nunique()}")
print(f"电影数量: {len(movies)}")
print(f"评分数量: {len(ratings)}")

# -------------------------- 2. 构建用户-电影评分矩阵 --------------------------
# 构建 pivot 矩阵：行=用户，列=电影，值=评分（稀疏矩阵）
user_movie_matrix = ratings.pivot_table(index='userId', columns='movieId', values='rating').fillna(0)

# 为了提升准确性，减去用户平均分（调整余弦相似度）
user_means = user_movie_matrix.mean(axis=1)
normalized_matrix = user_movie_matrix.sub(user_means, axis=0).fillna(0)

# -------------------------- 3. 计算用户相似度（User-Based CF） --------------------------
# 计算用户之间的余弦相似度（基于调整后的评分向量）
user_similarity = cosine_similarity(normalized_matrix)
user_similarity_df = pd.DataFrame(user_similarity, index=user_movie_matrix.index, columns=user_movie_matrix.index)

print(f"用户相似度矩阵形状: {user_similarity_df.shape}")


# -------------------------- 4. 构建推荐函数 --------------------------
def memory_based_cf_recommendations(user_id, top_n=10, k_neighbors=20):
    """
    为指定用户推荐 top_n 部电影（User-Based Memory CF）
    - k_neighbors: 使用 Top-K 最相似用户
    """
    if user_id not in user_movie_matrix.index:
        print("用户不存在，返回热门电影")
        popular = ratings.groupby('movieId')['rating'].mean().sort_values(ascending=False).head(top_n)
        return movies[movies['movieId'].isin(popular.index)][['title', 'genres']]

    # 获取用户评分过的电影
    user_ratings = user_movie_matrix.loc[user_id]
    rated_movies = user_ratings[user_ratings > 0].index

    if len(rated_movies) == 0:
        print("该用户没有评分，返回热门电影")
        popular = ratings.groupby('movieId')['rating'].mean().sort_values(ascending=False).head(top_n)
        return movies[movies['movieId'].isin(popular.index)][['title', 'genres']]

    # 获取 Top-K 最相似用户（排除自己）
    similar_users = user_similarity_df[user_id].sort_values(ascending=False)[1:k_neighbors + 1].index

    # 预测分数：加权平均（权重=相似度）
    scores = pd.Series(0.0, index=user_movie_matrix.columns)
    sim_sums = pd.Series(0.0, index=user_movie_matrix.columns)

    for sim_user in similar_users:
        sim_score = user_similarity_df.loc[user_id, sim_user]
        sim_user_ratings = normalized_matrix.loc[sim_user]  # 使用调整后的评分
        scores += sim_score * sim_user_ratings
        sim_sums += abs(sim_score)

    # 恢复用户平均分
    predicted_scores = user_means[user_id] + (scores / (sim_sums + 1e-8))

    # 排除已看过的电影
    predicted_scores[rated_movies] = -np.inf

    # 取 top_n 高分
    top_movie_ids = predicted_scores.sort_values(ascending=False).head(top_n).index
    recommendations = movies[movies['movieId'].isin(top_movie_ids)][['title', 'genres']].copy()
    recommendations['predicted_score'] = predicted_scores[top_movie_ids].values

    return recommendations.sort_values('predicted_score', ascending=False)


# -------------------------- 5. 示例使用 --------------------------
# 随机选一个用户
sample_user = ratings['userId'].sample(1).iloc[0]
print(f"\n为用户 {sample_user} 推荐电影：")
recs = memory_based_cf_recommendations(sample_user, top_n=10)
print(recs)