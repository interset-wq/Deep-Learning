"""
回归问题 MPG数据集
模型评估
"""

from reg04 import y_pred, y_test
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 均方误差MSE
mse = mean_squared_error(y_test, y_pred)
# 平均绝对误差MAE
mae = mean_absolute_error(y_test, y_pred)
# 决定系数R-Squares
r2 = r2_score(y_test, y_pred)


if __name__ == "__main__":
    print("MSE", mse)
    print("MAE", mae)
    print("R-Square", r2)
