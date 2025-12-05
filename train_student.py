# @Version : 1.0
# @Author : Wuna
# @File : train_student.py
# @Time : 2024/2/29 10:27

import json
import torch
import torch.nn as nn
import torch.optim as optim
from model import Student_MLP
from model import DynamicGrape
from util import *
from trainer import Trainer


# 定义模型参数
input_dim = 405
output_dim = 256
hidden_dim = 256
num_epochs = 2000

args = get_config("config/hde-405/student/grape_all_model_student_T1_gnn1.json")
config = process_args(args)
print(json.dumps(config, indent=4, ensure_ascii=False))
trainer = Trainer(config)
# print(config.name)


dynamic_grape_instance = DynamicGrape(config)

# 定义MLP模型
mlp_model = Student_MLP(input_dim, hidden_dim, output_dim, dynamic_grape_instance)

# 定义损失函数、优化器
criterion = nn.MSELoss()
optimizer = optim.Adam(mlp_model.parameters(), lr=0.001)

# 进行训练迭代
for epoch in range(num_epochs):
    optimizer.zero_grad()
    x ,x_embed= dynamic_grape_instance(config)
    mlp_output = mlp_model(x)  # 前向传播获取 MLP 输出
    loss = criterion(mlp_output, x_embed)  # 计算损失
    loss.backward()  # 反向传播
    optimizer.step()  # 更新参数
    print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item()}')
