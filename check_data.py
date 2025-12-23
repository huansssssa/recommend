# check_data.py
import pandas as pd

df = pd.read_csv("ml-latest-small/ratings_mapped.csv")
print("userId range:", df['userId'].min(), "to", df['userId'].max())
print("movieId range:", df['movieId'].min(), "to", df['movieId'].max())
print("Unique users:", df['userId'].nunique())
print("Unique movies:", df['movieId'].nunique())

# 关键检查：movieId 是否覆盖 0 ~ max?
num_movies = df['movieId'].nunique()
max_mid = df['movieId'].max()
print(f"Is movieId continuous? {num_movies == max_mid + 1}")