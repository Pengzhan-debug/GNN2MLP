# @Version : 1.0
# @Author : Wuna
# @File : picture.py
# @Time : 2025/3/4 21:42
import matplotlib.pyplot as plt
import numpy as np
import cmath
import matplotlib.pyplot as plt
import numpy as np
import cmath

def poincare_disk_polygon(edges, depth=4):
    """ 递归生成庞加莱圆盘镶嵌图 """
    polygons = []

    def reflect(z, a):
        """ 双曲反射（Mobius变换） """
        return (z - a) / (1 - np.conj(a) * z)

    def generate_polygon(center, size, depth):
        """ 递归生成镶嵌结构 """
        if depth == 0:
            return
        points = [cmath.rect(size, 2 * np.pi * i / edges) + center for i in range(edges)]
        polygons.append(points)

        for p in points:
            generate_polygon(reflect(center, p), size / 2.5, depth - 1)  # 调整 size 的减小比例

    generate_polygon(0, 0.5, depth)
    return polygons

def plot_poincare_tiling(edges=7, depth=4):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_facecolor("none")  # 透明背景

    polygons = poincare_disk_polygon(edges, depth)
    for polygon in polygons:
        x, y = np.real(polygon), np.imag(polygon)
        plt.plot(np.append(x, x[0]), np.append(y, y[0]), color="blue", linewidth=0.8)

    # 画庞加莱圆盘边界
    circle = plt.Circle((0, 0), 1, color="blue", fill=False, linewidth=1.5)
    ax.add_patch(circle)

    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)

    # 保存透明背景的庞加莱镶嵌图
    plt.savefig("poincare_tiling.png", transparent=True, dpi=300)
    plt.show()

plot_poincare_tiling(edges=7, depth=5)
