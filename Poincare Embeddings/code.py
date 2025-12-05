import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import csv

# **读取初始特征向量**
embeddings_file = 'embeddings1.csv'
embeddings_df = pd.read_csv(embeddings_file, header=None)
initial_embeddings = torch.tensor(embeddings_df.values, dtype=torch.float32)
print(f"Initial embeddings - Max: {initial_embeddings.max().item()}, Min: {initial_embeddings.min().item()}")

# 放大初始嵌入向量并归一化
initial_embeddings *= 2  # 放大 3 倍
#这行代码的目的是计算每个汉字嵌入向量的 L2 范数，用于后续的归一化操作。归一化的目的是确保嵌入向量的范数小于 1，以满足 Poincaré Ball 的空间约束
norm = torch.norm(initial_embeddings, p=2, dim=-1, keepdim=True)
initial_embeddings = initial_embeddings / torch.clamp(norm, max=0.95)  # 确保范数 < 1
print(f"Normalized embeddings - Max: {initial_embeddings.max().item()}, Min: {initial_embeddings.min().item()}")

# **读取部件关系矩阵**
hde_file = 'hde.csv'
hde_df = pd.read_csv(hde_file, header=None)
hde_tensor = torch.tensor(hde_df.values, dtype=torch.float32)

# **生成正负样本对**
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

            if min_share <= shared_parts <= max_share and (node1, node2) not in positive_pairs and (node2, node1) not in positive_pairs:
                negative_pairs.append((node1, node2))
                break
            attempts += 1

        if attempts == max_attempts:
            raise ValueError("无法生成足够的负样本对")

    return torch.tensor(positive_pairs, dtype=torch.long), torch.tensor(negative_pairs, dtype=torch.long)

positive_pairs, negative_pairs = generate_pairs(hde_tensor, 128)
print(f"生成的正样本对数量: {len(positive_pairs)}")
print(f"生成的负样本对数量: {len(negative_pairs)}")

# **指数映射（Exp Map）**
def exp_map(x, v, epsilon=1e-5):
    """Poincaré Ball 的指数映射（从切空间投影到球面）"""
    norm_v = torch.norm(v, p=2, dim=-1, keepdim=True) + epsilon
    norm_x = torch.norm(x, p=2, dim=-1, keepdim=True)

    # 计算 λ_x，避免接近 1 时除以 0
    lambda_x = 2 / (1 - torch.clamp(norm_x ** 2, max=0.99))

    # 计算扩展向量，并确保数值稳定
    scaled_v = torch.tanh(norm_v / 2) * v / (norm_v + epsilon)
    exp_map_result = x + lambda_x * scaled_v

    # 重新归一化，确保点仍然在 Poincaré Ball 内
    norm_exp_map_result = torch.norm(exp_map_result, p=2, dim=-1, keepdim=True)
    exp_map_result = exp_map_result / torch.clamp(norm_exp_map_result, min=epsilon, max=0.99)

    return exp_map_result


# **对数映射（Log Map）**
def log_map(x, y, epsilon=1e-5):
    """Poincaré Ball 的对数映射（从球面投影回切空间）"""
    diff = y - x
    norm_diff = torch.norm(diff, p=2, dim=-1, keepdim=True) + epsilon
    norm_x = torch.norm(x, p=2, dim=-1, keepdim=True)

    # 计算 λ_x，避免极端情况
    lambda_x = 2 / (1 - torch.clamp(norm_x ** 2, max=0.99))

    # 计算对数映射，避免超出 atanh 允许的范围
    atanh_input = torch.clamp(norm_diff, min=0, max=0.99)
    log_map_result = torch.atanh(atanh_input) * diff / (norm_diff + epsilon) / lambda_x

    return log_map_result

# **Poincaré Embedding 模型**
class PoincareEmbedding(nn.Module):
    def __init__(self, initial_embeddings):
        super(PoincareEmbedding, self).__init__()
        with torch.no_grad():
            # 以零点作为切平面，初始特征投影到 Poincaré Ball
            self.embeddings = nn.Parameter(exp_map(torch.zeros_like(initial_embeddings), initial_embeddings))

    def poincare_distance(self, x, y):
        """Poincaré 距离公式"""
        epsilon = 1e-5
        norm_x = torch.clamp(torch.norm(x, p=2, dim=-1, keepdim=True), min=epsilon, max=1 - epsilon)
        norm_y = torch.clamp(torch.norm(y, p=2, dim=-1, keepdim=True), min=epsilon, max=1 - epsilon)
        sq_dist = torch.sum((x - y) ** 2, dim=-1)
        denominator = (1 - norm_x ** 2) * (1 - norm_y ** 2) + epsilon
        return torch.acosh(torch.clamp(1 + 2 * sq_dist / denominator + epsilon, min=1 + 1e-5))

    def forward(self, positive_pairs, negative_pairs):
        pos_emb = self.embeddings[positive_pairs]
        neg_emb = self.embeddings[negative_pairs]

        pos_distance = self.poincare_distance(pos_emb[:, 0], pos_emb[:, 1])
        neg_distance = self.poincare_distance(neg_emb[:, 0], neg_emb[:, 1])

        # 添加调试输出
        # print(f"Pos distance: {pos_distance.min().item()}, {pos_distance.max().item()}")
        # print(f"Neg distance: {neg_distance.min().item()}, {neg_distance.max().item()}")

        # 双曲对比损失
        margin = 2.0
        loss = torch.mean(torch.relu(margin + pos_distance - neg_distance))
        return loss

def poincare_loss(pos_distance, neg_distance, alpha=2.0, beta=1.0, margin=2.0):
    """
    自适应双曲对比损失
    alpha: 控制正样本的收缩程度
    beta: 控制负样本的扩展程度
    margin: 负样本应至少达到的最小距离
    """
    pos_loss = torch.mean(torch.exp(alpha * (pos_distance - 2)))  # 让正样本的距离尽可能小
    neg_loss = torch.mean(torch.exp(-beta * (neg_distance - margin)))  # 让负样本的距离尽可能大
    return pos_loss + neg_loss

# **训练配置**
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PoincareEmbedding(initial_embeddings.to(device))
optimizer = optim.Adam(model.parameters(), lr=0.00001)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=200, gamma=0.5)
# **训练循环**
num_epochs = 1000
for epoch in range(num_epochs):
    optimizer.zero_grad()

    # 计算 Log Map，将梯度转换到切空间
    with torch.no_grad():
        embeddings_log = log_map(model.embeddings, torch.zeros_like(model.embeddings))

    # **检查 nan**
    if torch.isnan(embeddings_log).any():
        print("检测到 nan，提前终止训练")
        break

    loss = model(positive_pairs.to(device), negative_pairs.to(device))


    if torch.isnan(loss).any():
        print("检测到 loss 出现 nan，终止训练")
        break

    loss.backward()

    # **梯度裁剪**
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    # **优化更新**
    optimizer.step()

    # **Exp Map 投影回 Poincaré Ball**
    with torch.no_grad():
        model.embeddings.data = exp_map(torch.zeros_like(model.embeddings), embeddings_log)

    scheduler.step()

    if epoch % 100 == 0:
        print(f"Epoch [{epoch}/{num_epochs}], Loss: {loss.item()}")

# **保存优化后的嵌入**
optimized_embeddings = model.embeddings.detach().cpu().numpy()
if np.isnan(optimized_embeddings).any():
    print("检测到 NaN 值，正在替换...")
    optimized_embeddings = np.nan_to_num(optimized_embeddings, nan=0.0)  # 用 0 替换 NaN 值

output_file = 'optimized_embeddings1.csv'
with open(output_file, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    for embedding in optimized_embeddings:
        writer.writerow(embedding)
print(f"CSV文件已保存到 {output_file}")


