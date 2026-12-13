"""
鸢尾花数据集
- 模型评估
"""

from knn02 import y_pred, y_test
from sklearn.metrics import classification_report, confusion_matrix

# 混淆矩阵
print("混淆矩阵")
print(confusion_matrix(y_test, y_pred))

# 分类模型评估报告
print("评估报告")
print(classification_report(y_test, y_pred))
