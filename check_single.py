# check_single_interaction.py
import pandas as pd

ratings = pd.read_csv("ml-latest-small/ratings_mapped.csv")
user_counts = ratings.groupby('userId').size()
single_users = (user_counts == 1).sum()
total_users = len(user_counts)

print(f"总用户数: {total_users}")
print(f"只有 1 条评分的用户数: {single_users}")
print(f"占比: {single_users / total_users:.2%}")