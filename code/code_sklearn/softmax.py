import matplotlib.pyplot as plt
import numpy as np


def softmax(z):
    """softmax: 把任意实数向量变成和为 1 的概率分布

    公式: softmax(z)_i = e^z_i / sum(e^z_j)
    支持批量输入: (n, k) 的矩阵按最后一维(每行)独立计算
    """
    z = np.asarray(z, dtype=float)
    z = z - z.max(axis=-1, keepdims=True)  # 数值稳定: 先减去最大值, 防止 exp 溢出
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def softmax_graph():
    """绘制三分类 softmax 概率随分数变化的曲线"""
    x = np.linspace(-5, 5, 200)
    # 固定 class 1/2 的分数为 0, 让 class 0 的分数从 -5 扫到 5
    scores = np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=1)  # (200, 3)
    probs = softmax(scores)  # 每行独立做 softmax, 输出 (200, 3)

    # plt 三步: plot 画线 -> 装饰 -> show; 三条曲线的概率之和恒为 1
    for i in range(probs.shape[1]):
        plt.plot(x, probs[:, i], label=f"class {i}")
    plt.axvline(0, color="gray", linewidth=0.8)  # x=0 处三类打平, 概率各 1/3
    plt.title("softmax (scores = [x, 0, 0])")
    plt.xlabel("score of class 0")
    plt.grid(True)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    demo = [1.0, 2.0, 3.0]
    result = softmax(demo)
    print(f"softmax({demo}) = {np.round(result, 4)}  # 和为 {result.sum():.1f}")
    softmax_graph()
