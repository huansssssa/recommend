import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

# -------------------------- 1. 加载数据 --------------------------
# 请将路径修改为你的解压目录
data_dir = 'ml-latest-small'  # 例如 '/path/to/ml-latest'

movies = pd.read_csv(os.path.join(data_dir, 'movies.csv'))
ratings = pd.read_csv(os.path.join(data_dir, 'ratings.csv'))
tags = pd.read_csv(os.path.join(data_dir, 'tags.csv'))

print(f"电影数量: {len(movies)}")
print(f"评分数量: {len(ratings)}")
print(f"标签数量: {len(tags)}")

# -------------------------- 2. 构建电影内容特征 --------------------------
# 先处理 genres：将 '|' 分隔的 genres 转成空格分隔的字符串
movies['genres'] = movies['genres'].str.replace('|', ' ', regex=False)

# 处理 tags：安全合并每个电影的标签（排除 NaN，转小写，去重）
movie_tags = (
    tags[tags['tag'].notna()]                    # 去除 tag 为 NaN 的行
        .assign(tag=lambda df: df['tag'].str.lower())  # 转小写
        .groupby('movieId')['tag']
        .apply(lambda x: ' '.join(sorted(x.unique())))  # 去重并连接（sorted 可选，确保顺序一致）
        .reset_index(name='tags_str')
)

# 合并到 movies
movies = movies.merge(movie_tags, on='movieId', how='left')
movies['tags_str'] = movies['tags_str'].fillna('')  # 无标签填空

# 最终内容特征：genres + tags
movies['content'] = movies['genres'] + ' ' + movies['tags_str']

# 使用 TF-IDF 向量化
tfidf = TfidfVectorizer(stop_words='english', min_df=2)
tfidf_matrix = tfidf.fit_transform(movies['content'])

print(f"TF-IDF 矩阵形状: {tfidf_matrix.shape}")

# 计算电影之间的余弦相似度（item-item similarity）
item_similarity = cosine_similarity(tfidf_matrix, tfidf_matrix)
item_similarity_df = pd.DataFrame(item_similarity, index=movies['movieId'], columns=movies['movieId'])


# -------------------------- 3. 构建推荐函数 --------------------------
def get_content_based_recommendations(user_id, top_n=10):
    """
    为指定用户推荐 top_n 部电影（内容推荐）
    """
    # 获取用户看过的电影（评分 >= 4.0 视为喜欢）
    user_ratings = ratings[ratings['userId'] == user_id]
    liked_movies = user_ratings[user_ratings['rating'] >= 4.0]['movieId'].tolist()

    if len(liked_movies) == 0:
        print("该用户没有高评分电影，返回热门电影")
        popular = ratings.groupby('movieId')['rating'].mean().sort_values(ascending=False).head(top_n)
        return movies[movies['movieId'].isin(popular.index)][['title', 'genres']]

    # 计算用户 profile：喜欢电影的相似度加权平均（这里用相似度矩阵）
    scores = np.zeros(len(movies))
    for movie_id in liked_movies:
        if movie_id in item_similarity_df.index:
            scores += item_similarity_df[movie_id].values

    # 已看过的电影分数设为 -1（排除）
    watched = user_ratings['movieId'].tolist()
    scores[movies['movieId'].isin(watched)] = -1

    # 取分数最高的 top_n
    top_indices = np.argsort(scores)[-top_n:][::-1]
    recommendations = movies.iloc[top_indices][['title', 'genres']]
    recommendations['score'] = scores[top_indices]

    return recommendations


# -------------------------- 4. 示例使用 --------------------------
# 随机选一个用户（你可以改成任意 userId）
sample_user = ratings['userId'].sample(1).iloc[0]
print(f"\n为用户 {sample_user} 推荐电影：")
recs = get_content_based_recommendations(sample_user, top_n=10)
print(recs)


# 如果想基于单部电影推荐类似电影（不依赖用户）
def recommend_similar_movies(movie_title, top_n=10, case_insensitive=True):
    """
    根据电影标题（支持部分匹配，不区分大小写）推荐相似电影
    """
    # 过滤标题包含 movie_title 的电影（不区分大小写）
    mask = movies['title'].str.contains(movie_title, case=case_insensitive, na=False, regex=False)
    matched_movies = movies[mask]

    if matched_movies.empty:
        print(f"未找到包含 '{movie_title}' 的电影，请检查标题是否正确。")
        # 返回一些热门电影作为 fallback
        popular = ratings.groupby('movieId').size().sort_values(ascending=False).head(top_n)
        return movies[movies['movieId'].isin(popular.index)][['title', 'genres']].head(top_n)

    if len(matched_movies) > 1:
        print(f"找到多部匹配的电影，取第一部：")
        print(matched_movies[['title', 'genres']])

    # 取第一部匹配的电影
    movie_id = matched_movies['movieId'].iloc[0]
    movie_title_found = matched_movies['title'].iloc[0]
    print(f"基于电影：{movie_title_found} (movieId: {movie_id}) 推荐相似电影：")

    # 获取相似度分数，排除自己本身，取 top_n
    similar_scores = item_similarity_df[movie_id].sort_values(ascending=False)
    similar_scores = similar_scores.drop(movie_id)  # 排除自己
    top_similar_ids = similar_scores.head(top_n).index

    recommendations = movies[movies['movieId'].isin(top_similar_ids)][['title', 'genres']].copy()
    recommendations['similarity_score'] = similar_scores[top_similar_ids].values

    return recommendations.sort_values('similarity_score', ascending=False)


# 示例：推荐类似 Toy Story 的电影
print("\n类似 'Toy Story' 的电影：")
print(recommend_similar_movies('Toy Story', top_n=10))