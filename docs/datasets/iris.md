# 鸢尾花数据集

sklearn 内置，多分类问题（三分类）

```python
from sklearn.datasets import load_iris
```

样本总数 150 条

features (4): 单位都是cm
- Sepal length 花萼长度
- Sepal width 花萼宽度
- Petal length 花瓣长度
- Petal width 花瓣宽度

class label (1): 类别标签（0，1，2）
- 0 山鸢尾（Iris setosa）
- 1 多彩鸢尾（Iris versicolor）
- 2 维吉尼亚鸢尾（Iris virginica）