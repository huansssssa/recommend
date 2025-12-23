import pandas as pd
from collections import defaultdict
from itertools import combinations
from tqdm import tqdm

ratings = pd.read_csv("ml-latest-small/ratings_mapped.csv")  # ✅ 使用映射后数据
movie_users = defaultdict(list)
for row in ratings.itertuples():
    movie_users[row.movieId].append(row.userId)

pair_count = defaultdict(int)

print("Building social graph (ml-latest-small)...")
for users in tqdm(movie_users.values()):
    users = list(set(users))
    for u, v in combinations(users, 2):
        pair_count[(u, v)] += 1

T = 3  # small 数据集阈值
edges = [(u, v) for (u, v), c in pair_count.items() if c >= T]

social = pd.DataFrame(edges, columns=["u", "v"])
social.to_csv("ml-latest-small/social_edges.csv", index=False)

print(f"Social edges: {len(social)}")
