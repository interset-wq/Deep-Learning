"""
加载鸢尾花数据集
"""

from sklearn.datasets import load_iris

# 加载鸢尾花数据集
iris = load_iris()

# 数据集介绍
print(iris.DESCR)

# 特征
X = iris.data
# 标签
y = iris.target

if __name__ == "__main__":
    print(type(X), type(y))
    print(X[0], y[0])
