"""
回归问题 MPG数据集
训练模型
"""

from reg03 import df
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

"""划分数据集"""
# 通过.values将df转为数组
X = df.drop(columns=["mpg"]).values
y = df.mpg.values

X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8)

"""训练模型"""
model = LinearRegression()
model.fit(X_train, y_train)

"""做出预测"""
y_pred = model.predict(X_test)


if __name__ == "__main__":
    print("斜率", model.coef_)
    print("截距", model.intercept_)
