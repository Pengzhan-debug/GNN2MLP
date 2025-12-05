import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import csv
from itertools import combinations

# 读取初始特征向量
embeddings_file = 'embeddings1.csv'
embeddings_df = pd.read_csv(embeddings_file, header=None)
initial_embeddings = torch.tensor(embeddings_df.values, dtype=torch.float32)
print(f"Initial embeddings - Max: {initial_embeddings.max().item()}, Min: {initial_embeddings.min().item()}")

# 放大初始嵌入向量并归一化
initial_embeddings *= 2  # 放大2倍
norm = torch.norm(initial_embeddings, p=2, dim=-1, keepdim=True)
initial_embeddings = initial_embeddings / torch.clamp(norm, max=0.95)  # 确保范数 < 1
print(f"Normalized embeddings - Max: {initial_embeddings.max().item()}, Min: {initial_embeddings.min().item()}")

# 读取部件关系矩阵
hde_file = 'hde.csv'
hde_df = pd.read_csv(hde_file, header=None)
hde_tensor = torch.tensor(hde_df.values, dtype=torch.float32)


# 生成正负样本对
def generate_pairs(hde_tensor, num_pairs):
    """生成正负样本对"""
    positive_pairs, negative_pairs = [], []
    num_nodes = hde_tensor.shape[0]

    # 生成正样本对
    for _ in range(num_pairs):
        while True:
            node1, node2 = np.random.choice(num_nodes, 2, replace=False)
            if torch.sum(hde_tensor[node1] * hde_tensor[node2]) > 0:  # 正样本：有共享部件
                positive_pairs.append((node1, node2))
                break

    # 生成负样本对
    for _ in range(num_pairs):
        attempts = 0
        max_attempts = 5000
        while attempts < max_attempts:
            node1, node2 = np.random.choice(num_nodes, 2, replace=False)
            num_parts_node1 = torch.sum(hde_tensor[node1]).item()
            num_parts_node2 = torch.sum(hde_tensor[node2]).item()
            shared_parts = torch.sum(hde_tensor[node1] * hde_tensor[node2]).item()

            # 确保部件数量相近 |N(x) - N(y)| ≤ 5
            if abs(num_parts_node1 - num_parts_node2) > 5:
                attempts += 1
                continue

            # 确保共享部件比例适中
            avg_parts = (num_parts_node1 + num_parts_node2) / 2
            min_share = 0.3 * avg_parts
            max_share = 0.7 * avg_parts

            if min_share <= shared_parts <= max_share and (node1, node2) not in positive_pairs and (
            node2, node1) not in positive_pairs:
                negative_pairs.append((node1, node2))
                break
            attempts += 1

        if attempts == max_attempts:
            raise ValueError("无法生成足够的负样本对")

    return torch.tensor(positive_pairs, dtype=torch.long), torch.tensor(negative_pairs, dtype=torch.long)


positive_pairs, negative_pairs = generate_pairs(hde_tensor, 128)
print(f"生成的正样本对数量: {len(positive_pairs)}")
print(f"生成的负样本对数量: {len(negative_pairs)}")


# 双曲空间操作函数
def mobius_add(x, y, c=1.0, eps=1e-5):
    """Mobius加法 ⊕"""
    xy = torch.sum(x * y, dim=-1, keepdim=True)
    x2 = torch.sum(x ** 2, dim=-1, keepdim=True)
    y2 = torch.sum(y ** 2, dim=-1, keepdim=True)
    denominator = 1 + 2 * c * xy + c ** 2 * x2 * y2 + eps
    return (x + y + c * xy * y) / denominator


def expmap(x, v, c=1.0, eps=1e-5):
    """指数映射（从切空间到双曲空间）"""
    c_tensor = torch.tensor(c, device=x.device)  # 将c转换为张量
    norm_v = torch.norm(v, p=2, dim=-1, keepdim=True) + eps
    lambda_x = 2 / (1 - c * torch.norm(x, p=2, dim=-1, keepdim=True) ** 2 + eps)
    scale = torch.tanh(torch.sqrt(c_tensor) * lambda_x * norm_v / 2) / (torch.sqrt(c_tensor) * norm_v + eps)
    return mobius_add(x, scale * v, c)


def logmap(x, y, c=1.0, eps=1e-5):
    """对数映射（从双曲空间到切空间）"""
    c_tensor = torch.tensor(c, device=x.device)  # 将c转换为张量
    diff = mobius_add(-x, y, c)
    norm_diff = torch.norm(diff, p=2, dim=-1, keepdim=True) + eps
    lambda_x = 2 / (1 - c * torch.norm(x, p=2, dim=-1, keepdim=True) ** 2 + eps)
    return (2 / (torch.sqrt(c_tensor) * lambda_x + eps)) * torch.atanh(
        torch.sqrt(c_tensor) * norm_diff) * diff / norm_diff


def poincare_distance(x, y, c=1.0, eps=1e-5):
    """Poincaré距离"""
    c_tensor = torch.tensor(c, device=x.device)  # 将c转换为张量
    norm_x = torch.norm(x, p=2, dim=-1)
    norm_y = torch.norm(y, p=2, dim=-1)
    sq_dist = torch.sum((x - y) ** 2, dim=-1)
    denominator = (1 - c * norm_x ** 2) * (1 - c * norm_y ** 2) + eps
    return torch.acosh(1 + 2 * c * sq_dist / denominator) / torch.sqrt(c_tensor)


# Poincaré Embedding模型
class PoincareEmbedding(nn.Module):
    def __init__(self, initial_embeddings, c=1.0):
        super(PoincareEmbedding, self).__init__()
        self.c = c
        with torch.no_grad():
            # 初始投影到双曲空间
            self.embeddings = nn.Parameter(expmap(torch.zeros_like(initial_embeddings), initial_embeddings, c))

    def forward(self, positive_pairs, negative_pairs):
        pos_emb = self.embeddings[positive_pairs]
        neg_emb = self.embeddings[negative_pairs]

        pos_distance = poincare_distance(pos_emb[:, 0], pos_emb[:, 1], self.c)
        neg_distance = poincare_distance(neg_emb[:, 0], neg_emb[:, 1], self.c)

        # 对比损失
        margin = 2.0
        loss = torch.mean(torch.relu(margin + pos_distance - neg_distance))
        return loss


# 训练配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PoincareEmbedding(initial_embeddings.to(device)).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.00001)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=200, gamma=0.5)

# 训练循环
num_epochs = 1000
for epoch in range(num_epochs):
    optimizer.zero_grad()

    # 计算对数映射（用于梯度计算）
    with torch.no_grad():
        embeddings_log = logmap(torch.zeros_like(model.embeddings), model.embeddings, model.c)

    # 检查数值稳定性
    if torch.isnan(embeddings_log).any():
        print("检测到nan值，提前终止训练")
        break

    loss = model(positive_pairs.to(device), negative_pairs.to(device))

    if torch.isnan(loss).any():
        print("检测到loss出现nan，终止训练")
        break

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    # 投影回双曲空间
    with torch.no_grad():
        model.embeddings.data = expmap(torch.zeros_like(model.embeddings), embeddings_log, model.c)

    scheduler.step()

    if epoch % 100 == 0:
        print(f"Epoch [{epoch}/{num_epochs}], Loss: {loss.item()}")

# 保存优化后的嵌入
optimized_embeddings = model.embeddings.detach().cpu().numpy()
if np.isnan(optimized_embeddings).any():
    print("检测到NaN值，正在替换...")
    optimized_embeddings = np.nan_to_num(optimized_embeddings, nan=0.0)

output_file = 'optimized_embeddings1.csv'
with open(output_file, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    for embedding in optimized_embeddings:
        writer.writerow(embedding)
print(f"CSV文件已保存到 {output_file}")