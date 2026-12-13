"""
鸢尾花数据集
- 读取数据集
- 划分数据集，80%用于训练，20%用于测试
- kNN分类
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

"""读取数据集"""
X, y = load_iris(return_X_y=True)
"""划分数据集"""
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8)

"""kNN分类"""
# 创建模型
model = KNeighborsClassifier()
# 训练模型
model.fit(X_train, y_train)
# 基于模型进行预测
y_pred = model.predict(X_test)

if __name__ == "__main__":
    print(y_pred == y_test)
    # 准确率
    print(model.score(X_test, y_test))
