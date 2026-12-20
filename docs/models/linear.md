# 线性模型

```python
# 线性回归
from sklearn.linear_model import LinearRegression
# 岭回归L2
from sklearn.linear_model import Ridge
# 套索回归L1
from sklearn.linear_model import Lasso
# 随机梯度下降求解回归问题
from sklearn.linear_model import SGDRegressor
```

## SGD 有多个超参数

- loss 损失函数
- penalty 正则化方法
  - l2
  - l1
  - elasticnet
  - None