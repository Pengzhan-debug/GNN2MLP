# -*- coding:utf-8 -*-
"""
@Time: 2022/03/11 20:39
@Author: KI
@File: main.py
@Motto: Hungry And Humble
"""

import numpy as np
import networkx as nx
import pandas as pd
from node2vec import Node2Vec
from args import args_parser
import csv
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib

# 配置matplotlib使用支持中文的字体
font_dirs = ['C:\\Windows\\Fonts']
font_files = fm.findSystemFonts(fontpaths=font_dirs)
# 加载字体文件
for font_file in font_files:
    fm.fontManager.addfont(font_file)

matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题



def create_hanzi_graph(csv_file):
    # 读取csv文件
    df = pd.read_csv(csv_file, header=None, encoding="gbk")
    # 创建一个无向图
    G = nx.Graph()

    for index, row in df.iterrows():
        G.add_node(row[0])  # row[0] 为汉字

        if index % 100 == 0:  # 每添加100个节点打印一次进度
            print(f"Added {index} nodes.")


    # 获取部件列的numpy数组
    parts_matrix = df.iloc[:, 1:].values

    total_edges = len(df) * (len(df) - 1) // 2
    current_edge = 0

    # 添加边
    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            common_parts = np.sum((parts_matrix[i] > 0) & (parts_matrix[j] > 0))
            if common_parts > 0:
                G.add_edge(df.iloc[i, 0], df.iloc[j, 0], weight=common_parts)

            current_edge += 1
            if current_edge % 1000 == 0:
                progress = current_edge / total_edges * 100
                print(f"Edge addition progress: {progress:.2f}%")
    return G


def visualize_graph(G):
    # 使用spring布局
    pos = nx.spring_layout(G, k=0.3)

    node_color = (192 / 255, 213 / 255, 245 / 255)
    # 绘制节点
    nx.draw_networkx_nodes(G, pos, node_size=60, node_color=node_color, alpha=0.7)

    # 绘制边
    nx.draw_networkx_edges(G, pos, width=0.5, edge_color='gray', alpha=0.5, style='dashed')

    # 绘制节点标签（使用默认标签）
    nx.draw_networkx_labels(G, pos, font_size=8, font_color='black', font_family="sans-serif", font_weight='bold')

    plt.title("汉字关系图", fontsize=14, fontweight='bold', color='black')
    plt.axis("off")
    plt.show()

def main():
    args = args_parser()
    # 使用新的图构建方法
    G = create_hanzi_graph(r'C:\Users\Administrator\Desktop\node2vec-csdn\node2vec-main\hde.csv')  # 这里替换为你的csv文件路径
    # 统计孤立节点的个数
    isolated_nodes = list(nx.isolates(G))
    num_isolated_nodes = len(isolated_nodes)
    print(f"Number of isolated nodes: {num_isolated_nodes}")

    print("Graph built, number of nodes:", len(G.nodes))
    print("Graph built, number of edges:", len(G.edges))


    # 可视化图
    visualize_graph(G)
    print("Graph visualization completed.")

    # 训练node2vec模型并获取嵌入
    vec = Node2Vec(args, G)
    embeddings = vec.learning_features()
    # print(embeddings)

    with open('embeddings.csv', 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        for embedding in embeddings:
            writer.writerow(embedding)
    print("CSV文件已保存.")


if __name__ == '__main__':
    main()