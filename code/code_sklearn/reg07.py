"""
随机梯度下降求解回归问题
"""

from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

from reg03 import df
from reg04 import X, y
from reg06 import model_la

"""特征选择
Lasso得到的coef为0的不选
"""
feats = df.drop(columns=["mpg"]).columns  # 8 个特征名, 顺序与 X 的列一致
coefs = model_la.coef_  # reg06 中 Lasso(未标准化)学到的 8 个系数
print(f"{'No':<4}{'Feature':<14}{'Coef':>12}")
print("-" * 30)
for i, (f, c) in enumerate(zip(feats, coefs)):
    print(f"{i:<4}{f:<14}{c:>12.4f}")
print()
# 1 2 3 5不为0，被选中

"""标准化"""
scaler = StandardScaler()
# 特征选择
scaler_X = scaler.fit_transform(X[:, [1, 2, 3, 5]])

"""划分数据集"""
X_train, X_test, y_train, y_test = train_test_split(scaler_X, y, train_size=0.8)

"""训练模型"""
# SGD
model = SGDRegressor()
model.fit(X_train, y_train)
# 线性回归对照
model_linear = LinearRegression()
model_linear.fit(X_train, y_train)

"""做出预测"""
y_pred = model.predict(X_test)

"""表格: 系数与截距对比"""
selected_feats = feats[[1, 2, 3, 5]]  # 标准化时选中的 4 列特征名
print(f"{'No':<4}{'Feature':<14}{'SGD Coef':>12}{'Linear Coef':>13}")
print('-' * 45)
for i, (f, c_sgd, c_lin) in enumerate(zip(selected_feats, model.coef_, model_linear.coef_)):
    print(f"{i:<4}{f:<14}{c_sgd:>12.4f}{c_lin:>13.4f}")
print('-' * 45)
print(f"{'':<4}{'Intercept':<14}{model.intercept_.item():>12.4f}{model_linear.intercept_.item():>13.4f}")
print()

"""模型评估"""
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_pred, y_test)
print('mse', mse)
print('r2', r2)
