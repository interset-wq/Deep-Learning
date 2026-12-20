import matplotlib.pyplot as plt
import numpy as np


def sigmoid(y, derivate=False):
    """sigmoid函数及其导数

    derivate=True 时返回导数: sigmoid'(y) = sigmoid(y) * (1 - sigmoid(y))
    """
    fy = 1 / (1 + np.exp(-y))  # 标准 sigmoid: 单调递增, 值域 (0, 1)
    if derivate:
        return fy * (1 - fy)
    return fy


def sigmoid_graph(derivate=False):
    """绘制 sigmoid 函数图像; derivate=True 时绘制其导数"""
    x = np.linspace(-10, 10, 200)  # 在 [-10, 10] 上均匀取 200 个点作横轴
    y = sigmoid(x, derivate=derivate)

    # plt 三步: plot 画线 -> 装饰(标题/网格/图例) -> show 显示
    plt.plot(x, y, label="sigmoid" if not derivate else "sigmoid derivative")
    plt.axhline(0, color="gray", linewidth=0.8)  # 水平参考线 y=0
    plt.axvline(0, color="gray", linewidth=0.8)  # 垂直参考线 x=0
    plt.title("sigmoid derivative" if derivate else "sigmoid")
    plt.grid(True)  # 显示网格
    plt.legend()  # 显示 label 图例
    plt.show()  # 弹窗显示图像


if __name__ == "__main__":
    sigmoid_graph()  # 原函数: S 形曲线
    sigmoid_graph(derivate=True)  # 导数: 以 0 为中心的钟形曲线, 峰值 0.25
