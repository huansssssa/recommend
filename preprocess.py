# preprocess.py
import pandas as pd
import pickle
import os

def main():
    data_dir = "ml-latest-small"
    output_dir = data_dir  # 也可以设为 "processed" 等

    # 1. 加载原始数据
    ratings = pd.read_csv(f"{data_dir}/ratings.csv")
    movies = pd.read_csv(f"{data_dir}/movies.csv")

    print(f"原始 ratings: {len(ratings)} 条")
    print(f"原始用户数: {ratings['userId'].nunique()}")
    print(f"原始电影数: {ratings['movieId'].nunique()}")

    # 2. 构建连续 ID 映射（仅保留 ratings 中出现的用户和电影）
    unique_users = sorted(ratings['userId'].unique())
    unique_items = sorted(ratings['movieId'].unique())

    user2idx = {uid: idx for idx, uid in enumerate(unique_users)}
    item2idx = {mid: idx for idx, mid in enumerate(unique_items)}

    idx2user = {idx: uid for uid, idx in user2idx.items()}
    idx2item = {idx: mid for mid, idx in item2idx.items()}

    # 3. 转换 ratings 的 ID
    ratings['userId'] = ratings['userId'].map(user2idx)
    ratings['movieId'] = ratings['movieId'].map(item2idx)

    # 确保没有 NaN（理论上不会，但安全起见）
    ratings = ratings.dropna().astype({'userId': int, 'movieId': int})

    # 4. 保存映射文件
    id_maps = {
        "user2idx": user2idx,
        "idx2user": idx2user,
        "item2idx": item2idx,
        "idx2item": idx2item
    }
    with open(f"{output_dir}/id_maps.pkl", "wb") as f:
        pickle.dump(id_maps, f)

    # 5. 保存映射后的 ratings
    ratings.to_csv(f"{output_dir}/ratings_mapped.csv", index=False)

    # 6. （可选）保存映射后的 movies（只保留 ratings 中出现的电影）
    movies_in_ratings = set(unique_items)
    movies_filtered = movies[movies['movieId'].isin(movies_in_ratings)].copy()
    movies_filtered['movieId'] = movies_filtered['movieId'].map(item2idx)
    movies_filtered = movies_filtered.dropna().astype({'movieId': int})
    movies_filtered.to_csv(f"{output_dir}/movies_mapped.csv", index=False)

    print("\n✅ 预处理完成！")
    print(f"新用户数: {len(unique_users)}")
    print(f"新电影数: {len(unique_items)}")
    print(f"映射后 ratings: {len(ratings)} 条")
    print(f"文件已保存至 {output_dir}/:")
    print("  - ratings_mapped.csv")
    print("  - movies_mapped.csv")
    print("  - id_maps.pkl")

if __name__ == "__main__":
    main()