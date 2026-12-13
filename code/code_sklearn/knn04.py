"""
鸢尾花数据集
- 加载数据集
- 划分数据集
- 网格搜索交叉验证训练模型
- 预测
- 评估模型
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix

"""加载数据集"""
X, y = load_iris(return_X_y=True)

"""划分数据集"""
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8)

"""训练模型"""
# 网格搜索 交叉验证
gscv = GridSearchCV(
    # 模型
    estimator=KNeighborsClassifier(),
    # 超参数组合
    param_grid={
        'n_neighbors': list(range(1, 16, 2)),
        'weights': ['uniform', 'distance'],
        'p': [1, 2]
    },
    # 5折交叉验证
    cv=5 
)
# 训练模型
gscv.fit(X_train, y_train)

# 最优参数组合和模型
print('最优参数:', gscv.best_params_)
print('评分:', gscv.best_score_)

"""基于模型进行预测"""
# 自动使用最优的参数组合
y_pred = gscv.predict(X_test)

"""模型评估"""
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
