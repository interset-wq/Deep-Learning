# MPG

回归问题

每加仑燃料行驶的里程（Miles Per Gallon, MPG）

数据条数 398 条，horsepower列有 6 个空值

sklearn没有内置这个数据集

在线读取数据集：

```python
import ssl
import pandas as pd

ssl._create_default_https_context = ssl._create_unverified_context
df = pd.read_csv('https://archive.ics.uci.edu/static/public/9/data.csv')
df.info()
```

有以下列：

- car_name	汽车的名称，字符串，这个属性对建模暂时没有帮助
- features(7)
  - cylinders	气缸数量，整数
  - displacement	发动机排量（立方英寸），浮点数
  - horsepower	马力，浮点数，有空值需要提前处理
  - weight	汽车重量（磅），整数
  - acceleration	加速（0 - 60 mph所需时间），浮点数
  - model_year	模型年份（1970年 - 1982年），这里用的是两位的年份
  - origin	汽车来源（1 = 美国, 2 = 欧洲, 3 = 日本），这里的1、2、3应该视为三种类别而不是整数
- target(1)
  - mpg	车辆的燃油效率，每加仑行驶的里程（目标变量）
