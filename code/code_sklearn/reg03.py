"""回归问题 MPG数据集
horsepower列有空值
数据预处理
- 处理空值（直接删除有空值的数据）
- 处理字符串列（独热编码）
"""

import pandas as pd
from reg02 import df

# 删除有缺失值的数据
df = df.dropna()

"""
print(df.dtypes)
cylinders         int64
displacement    float64
horsepower      float64
weight            int64
acceleration    float64
model_year        int64
origin            int64 # origin实际上是枚举列（3个值，1 = 美国, 2 = 欧洲, 3 = 日本），数值代表某个产地
mpg             float64
"""

# origin 处理为独热编码
# 将三列减少为2列，删除第一列
# 美国 0 0
# 欧洲 1 0
# 日本 0 1
df = pd.get_dummies(df, columns=["origin"], drop_first=True)

if __name__ == "__main__":
    print(df.head(5))
