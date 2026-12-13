"""
在线读取MPG数据集
"""

import ssl

import pandas as pd

ssl._create_default_https_context = ssl._create_unverified_context
df = pd.read_csv("https://archive.ics.uci.edu/static/public/9/data.csv")

if __name__ == "__main__":
    df.info()
