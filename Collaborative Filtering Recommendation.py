import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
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
user_movie_matrix = ratings.pivot_table(index='userId', columns='movieId', values='rating')

# 填补 NaN 为 0（表示未评分）
user_movie_matrix = user_movie_matrix.fillna(0)

# 分割训练/测试集（可选，用于评估）
train_matrix, test_matrix = train_test_split(user_movie_matrix, test_size=0.2, random_state=42)

# -------------------------- 3. 计算电影相似度（Item-based CF） --------------------------
# 计算电影之间的余弦相似度（基于用户评分向量）
# 先转置矩阵（行=电影，列=用户）
item_similarity = cosine_similarity(user_movie_matrix.T)
item_similarity_df = pd.DataFrame(item_similarity, index=user_movie_matrix.columns, columns=user_movie_matrix.columns)

print(f"相似度矩阵形状: {item_similarity_df.shape}")


# -------------------------- 4. 构建推荐函数 --------------------------
def collaborative_filtering_recommendations(user_id, top_n=10):
    """
    为指定用户推荐 top_n 部电影（Item-based CF）
    """
    if user_id not in user_movie_matrix.index:
        print("用户不存在，返回热门电影")
        popular = ratings.groupby('movieId')['rating'].mean().sort_values(ascending=False).head(top_n)
        return movies[movies['movieId'].isin(popular.index)][['title', 'genres']]

    # 获取用户评分过的电影及评分
    user_ratings = user_movie_matrix.loc[user_id]
    rated_movies = user_ratings[user_ratings > 0].index

    if len(rated_movies) == 0:
        print("该用户没有评分，返回热门电影")
        popular = ratings.groupby('movieId')['rating'].mean().sort_values(ascending=False).head(top_n)
        return movies[movies['movieId'].isin(popular.index)][['title', 'genres']]

    # 预测分数：用户对每部电影的预测 = (相似电影的评分 * 相似度) / 相似度总和
    scores = pd.Series(0, index=user_movie_matrix.columns)
    for movie_id in rated_movies:
        if movie_id in item_similarity_df.index:
            sim_scores = item_similarity_df[movie_id]
            scores += sim_scores * user_ratings[movie_id]

    # 归一化（除以相似度总和，避免偏差）
    sim_sums = pd.Series(0, index=user_movie_matrix.columns)
    for movie_id in rated_movies:
        sim_sums += item_similarity_df[movie_id].abs()  # 用绝对值避免负相似

    scores = scores / (sim_sums + 1e-8)  # 避免除零

    # 排除已看过的电影
    scores[rated_movies] = -1

    # 取 top_n 高分
    top_movie_ids = scores.sort_values(ascending=False).head(top_n).index
    recommendations = movies[movies['movieId'].isin(top_movie_ids)][['title', 'genres']]
    recommendations['predicted_score'] = scores[top_movie_ids].values

    return recommendations.sort_values('predicted_score', ascending=False)


# -------------------------- 5. 示例使用 --------------------------
# 随机选一个用户
sample_user = ratings['userId'].sample(1).iloc[0]
print(f"\n为用户 {sample_user} 推荐电影：")
recs = collaborative_filtering_recommendations(sample_user, top_n=10)
print(recs)


# 如果想评估模型（可选，使用测试集计算 RMSE）
def evaluate_cf():
    predictions = []
    actuals = []
    for user_id in test_matrix.index:
        user_preds = collaborative_filtering_recommendations(user_id, top_n=len(test_matrix.columns))
        for movie_id in test_matrix.columns:
            actual = test_matrix.loc[user_id, movie_id]
            if actual > 0:
                pred = user_preds[user_preds['title'] == movies.loc[movies['movieId'] == movie_id, 'title'].iloc[0]][
                    'predicted_score'].iloc[0] if not user_preds.empty else 0
                predictions.append(pred)
                actuals.append(actual)
    rmse = np.sqrt(np.mean((np.array(predictions) - np.array(actuals)) ** 2))
    print(f"RMSE: {rmse}")

# evaluate_cf()  # 取消注释运行评估（可能较慢）