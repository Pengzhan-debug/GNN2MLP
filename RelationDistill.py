
import torch
import torch.nn.functional as F


def rank_based_matching_loss(P_teacher, P_student, delta=0.1):
    """
    计算排名匹配损失 (L_Rank)
    :param P_teacher: 教师模型预测的概率分布 (B, N)
    :param P_student: 学生模型预测的概率分布 (B, N)
    :param delta: 超参数，控制边界
    :return: 排名匹配损失
    """
    batch_size, num_nodes = P_teacher.shape
    loss = 0.0
    for v in range(batch_size):
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                p_ti, p_tj = P_teacher[v, i], P_teacher[v, j]
                p_si, p_sj = P_student[v, i], P_student[v, j]
                r = torch.sign(p_ti - p_tj) if abs(p_ti - p_tj) > delta else 0
                loss += F.relu(-r * (p_si - p_sj) + delta)
    return loss / (batch_size * num_nodes * (num_nodes - 1) / 2)


def distribution_based_matching_loss(P_teacher, P_student, tau=0.5):
    """
    计算分布匹配损失 (L_Dis) 通过 KL 散度
    :param P_teacher: 教师模型预测的概率分布 (B, N)
    :param P_student: 学生模型预测的概率分布 (B, N)
    :param tau: 温度参数
    :return: 分布匹配损失
    """
    P_teacher = F.softmax(P_teacher / tau, dim=-1)
    P_student = F.softmax(P_student / tau, dim=-1)
    loss = F.kl_div(P_student.log(), P_teacher, reduction='batchmean')
    return loss


def relation_distillation_loss(X_gnn_imputation,X_mlp_imputation, delta=0.1, tau=0.5, alpha=0.5):
    """
    计算关系蒸馏损失
    :param X_gnn: 教师模型边预测输出 (B, N)
    :param X_mlp: 学生模型边预测输出 (B, N)
    :param delta: 排名匹配的边界超参数
    :param tau: 分布匹配的温度参数
    :param alpha: 关系蒸馏损失中排名匹配和分布匹配的权重
    :return: 总关系蒸馏损失
    """
    P_teacher = F.softmax(X_gnn_imputation, dim=-1)  # 教师模型的边权值归一化
    P_student = F.softmax(X_mlp_imputation, dim=-1)  # 学生模型的边权值归一化

    loss_rank = rank_based_matching_loss(P_teacher, P_student, delta)
    loss_dis = distribution_based_matching_loss(P_teacher, P_student, tau)

    return alpha * loss_rank + (1 - alpha) * loss_dis
