# kNN k近邻算法

```python
from sklearn.neighbors import KNeighborsClassifier
```

超参数：
- n_neighbors 最近的邻居的数量，一般取奇数
- weights uniform/distance（相等/越近权重越高），距离权重
- algorithm
- leaf_size
- p 闵氏距离，默认采用p=2欧式距离