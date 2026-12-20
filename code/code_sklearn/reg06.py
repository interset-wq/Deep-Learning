"""
岭回归Ridge
拉索回归Lasso
"""

from reg04 import X_train, y_train, X_test, y_test

# 线性回归模型
from reg04 import model as model_l
from reg05 import mse as mse_l, r2 as r2_l

from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score

"""模型"""
# 岭回归
model_r = Ridge()
# 套索回归
model_la = Lasso()

"""训练模型"""
model_r.fit(X_train, y_train)
model_la.fit(X_train, y_train)

"""做出预测"""
y_pred_r = model_r.predict(X_test)
y_pred_la = model_la.predict(X_test)

"""模型评估"""
mse_r = mean_squared_error(y_test, y_pred_r)
mse_la = mean_squared_error(y_test, y_pred_la)

r2_r = r2_score(y_test, y_pred_r)
r2_la = r2_score(y_test, y_pred_la)

if __name__ == "__main__":
    # f-string 格式说明符: {表达式:填充符 对齐 总宽度 . 精度 类型}
    #   >  右对齐    <  左对齐    ^  居中
    #   .4f = 保留4位小数的定点数;  12 = 总宽度, 不足补空格
    #   注意: 对齐按字符数计算, 中文字符显示宽度是 2 格, 会导致表格错位
    #   coef_ 是数组(每个特征一个斜率), 不能用 .4f, 先格式化成字符串再对齐
    coef_l = model_l.coef_
    coef_r = model_r.coef_
    coef_la = model_la.coef_
    print(f"{'Model':<10}{'MSE':>12}{'R2':>12}{'Intercept':>14}")
    print("-" * 48)
    print(f"{'Linear':<10}{mse_l:>12.4f}{r2_l:>12.4f}{model_l.intercept_:>14.4f}")
    print(f"{'Ridge':<10}{mse_r:>12.4f}{r2_r:>12.4f}{model_r.intercept_:>14.4f}")
    print(f"{'Lasso':<10}{mse_la:>12.4f}{r2_la:>12.4f}{model_la.intercept_:>14.4f}")
    print(f"\nLinear coef: {coef_l}")
    print(f"Ridge  coef: {coef_r}")
    print(f"Lasso  coef: {coef_la}")
