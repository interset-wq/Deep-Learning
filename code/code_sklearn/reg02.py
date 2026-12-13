"""
删除MPG数据集的car_name
这一列对于模型训练没有用处
"""

from reg01 import df

df = df.drop(columns=["car_name"])


if __name__ == "__main__":
    print(len(df))

    print(df.columns)
    # 皮尔逊相关系数矩阵
    print(df.corr())

    # 检查是否有空值
    se = df.isnull().sum()  # 每列空值数
    print(se)
    # df.isnull().any()             # 每列是否有空值
    # df[df.isnull().any(axis=1)]   # 筛出含空值的行
    # df.isnull().sum().sort_values(ascending=False)  # 按缺失排序
