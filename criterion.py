# coding:utf-8
"""
Time: 2022/12/18 10:59
Author: eightyninth
File: Criterion.py
"""
import numpy as np
from torch.nn import MSELoss, CrossEntropyLoss
import torch
from torch.nn import functional as F
from torch_geometric import nn

from util import cos_distance
#
# class CosineSimilartyLoss(nn.Module):
#     def __init__(self):
#         super(CosineSimilartyLoss, self).__init__()
#
#     def __format__(self, y_pred, y_ture):
#         similarity = nn.functional.cosine_similarity(y_pred, y_ture)
#         return  1 - similarity

class Criterion:
    def __init__(self, config):
        """
        "damaged_loss": "ce",
        "biTransfer_loss": "mse",
        "recover_loss": "mse",
        "impute_loss": "mse",
        """
        if config.damaged_loss == "ce":
            self.damaged_loss = CrossEntropyLoss(reduction="none")
        else:
            raise NotImplementedError("Damaged loss not implement {} loss.".format(config.damaged_loss))


        if config.biTransfer_loss == "mse":
            self.biTransfer_loss = MSELoss(reduction="none")
        else:
            raise NotImplementedError("BiTransfer loss not implement {} loss.".format(config.damaged_loss))

        if config.recover_loss == "mse":
            self.recover_loss = MSELoss(reduction="none")
        else:
            raise NotImplementedError("Recover loss not implement {} loss.".format(config.damaged_loss))

        if config.impute_loss == "mse":
            self.impute_loss = MSELoss(reduction="none")
        else:
            raise NotImplementedError("Imputation loss not implement {} loss.".format(config.damaged_loss))

        if config.mlp_loss1 == "mse":
            self.mlp_loss1 = MSELoss(reduction="none")
        else:
            raise NotImplementedError("mlp loss not implement {} loss.".format(config.damaged_loss))
        if config.mlp_loss2 == "mse":
            self.mlp_loss2 = MSELoss(reduction="none")
        else:
            raise NotImplementedError("mlp loss not implement {} loss.".format(config.damaged_loss))
        if config.mlp_loss3 == "mse":
            self.mlp_loss3 = MSELoss(reduction="none")
        else:
            raise NotImplementedError("mlp loss not implement {} loss.".format(config.damaged_loss))

        if config.mlp_impute_loss == "mse":
            self.mlp_impute_loss = MSELoss(reduction="none")
        else:
            raise NotImplementedError(" loss not implement {} loss.".format(config.damaged_loss))

    def loss(self, Damaged, hde_recover, feat_recover, edges_recover, loss_mlp1,loss_mlp2,loss_mlp3, loss_mlp_impute):
        # (isDamaged, damas), (hde_pred, codes), (feat_recover, feat), (X, label_attr)
        if Damaged is not None:
            loss_damaged = self.damaged_loss(Damaged[0], Damaged[1].to(Damaged[0].device))
        else:
            loss_damaged = torch.zeros(1)
        if hde_recover is not None:
            loss_hdePred = self.biTransfer_loss(hde_recover[0], hde_recover[1][0].to(hde_recover[0].device))
        else:
            loss_hdePred = torch.zeros(1)
        if feat_recover is not None:
            loss_featRecover = self.recover_loss(feat_recover[0], feat_recover[1].to(feat_recover[0].device))
        else:
            loss_featRecover = torch.zeros(1)
        if edges_recover is not None:
            loss_edgeRecover = self.impute_loss(edges_recover[0], edges_recover[1].to(edges_recover[0].device))
        else:
            loss_edgeRecover = torch.zeros(1)
        if loss_mlp1 is not None:
            loss_mlp1 = self.mlp_loss1(loss_mlp1[0], loss_mlp1[1].to(loss_mlp1[0].device))
        else:
            loss_mlp1 = torch.zeros(1)
        if loss_mlp2 is not None:
            loss_mlp2 = self.mlp_loss2(loss_mlp2[0], loss_mlp2[1].to(loss_mlp2[0].device))
        else:
            loss_mlp2 = torch.zeros(1)
        if loss_mlp3 is not None:
            loss_mlp3 = self.mlp_loss3(loss_mlp3[0], loss_mlp3[1].to(loss_mlp3[0].device))
        else:
            loss_mlp3 = torch.zeros(1)
        if loss_mlp_impute is not None:
            loss_mlp_impute = self.mlp_impute_loss(loss_mlp_impute[0], loss_mlp_impute[1].to(loss_mlp_impute[0].device))
        else:
            loss_mlp_impute = torch.zeros(1)

        # mean
        loss_damaged = torch.mean(loss_damaged)
        loss_hdePred = torch.mean(loss_hdePred)
        loss_featRecover = torch.mean(loss_featRecover)
        loss_edgeRecover = torch.mean(loss_edgeRecover)
        loss_mlp1 = torch.mean(loss_mlp1)
        loss_mlp1 = 10000 * loss_mlp1
        loss_mlp2 = torch.mean(loss_mlp2)
        loss_mlp2 = 10000 * loss_mlp2
        loss_mlp3 = torch.mean(loss_mlp3)
        loss_mlp3 = 10000 * loss_mlp3
        loss_mlp_impute = torch.mean(loss_mlp_impute)
        loss_mlp_impute = 100000 * loss_mlp_impute
        return loss_damaged, loss_hdePred, loss_featRecover, loss_edgeRecover, loss_mlp1, loss_mlp2,loss_mlp3,loss_mlp_impute

    def val_params(self, hde_recover, feat_recover, edges_recover):
        hde_pred_mse, hde_pred_l1 = torch.zeros(1), torch.zeros(1)
        feat_recover_mse, feat_recover_l1 = torch.zeros(1), torch.zeros(1)
        edges_recover_mse_list, edges_recover_l1_list, edges_recover_mse, edges_recover_l1 = [], [], torch.zeros(
            1), torch.zeros(1)
        if hde_recover is not None:
            hde_pred_mse = F.mse_loss(hde_recover[0], hde_recover[1][0].to(hde_recover[0].device))
            hde_pred_l1 = F.l1_loss(hde_recover[0], hde_recover[1][0].to(hde_recover[0].device))
            hde_pred_mse = hde_pred_mse.detach().cpu().item()
            hde_pred_l1 = hde_pred_l1.detach().cpu().item()
        if feat_recover is not None:
            feat_recover_mse = F.mse_loss(feat_recover[0], feat_recover[1].to(feat_recover[0].device))
            feat_recover_l1 = F.l1_loss(feat_recover[0], feat_recover[1].to(feat_recover[0].device))
            feat_recover_mse = feat_recover_mse.detach().cpu().item()
            feat_recover_l1 = feat_recover_l1.detach().cpu().item()
        if edges_recover is not None:
            edges_recover_mse_list = F.mse_loss(edges_recover[0], edges_recover[1].to(edges_recover[0].device),
                                                reduction='none')
            edges_recover_l1_list = F.l1_loss(edges_recover[0], edges_recover[1].to(edges_recover[0].device),
                                              reduction='none')
            edges_recover_mse = torch.mean(edges_recover_mse_list)
            edges_recover_l1 = torch.mean(edges_recover_l1_list)
        return hde_pred_mse, hde_pred_l1, feat_recover_mse, feat_recover_l1, \
               edges_recover_mse_list.detach().cpu().numpy().tolist(), \
               edges_recover_l1_list.detach().cpu().numpy().tolist(), \
               edges_recover_mse.detach().cpu().item(), \
               edges_recover_l1.detach().cpu().item()

    def results(self, img_name, code_attr, code_index, label, label_candidate_code, label_candidate_words):

        code_attr = code_attr.detach().cpu()

        code_index_num = code_index[0].detach().cpu().numpy()
        label_index_len = len(code_index_num)
        _, label_index_list = np.unique(code_index_num, return_index=True)
        label_index_list = np.append(label_index_list, label_index_len)
        rets = []

        for i, (name, l, l_c) in enumerate(zip(img_name, label, label_candidate_code)):
            component_dim = l_c.shape[-1]
            cur_code = torch.zeros(component_dim, dtype=torch.float32)
            cur_code[code_index[1, label_index_list[i]: label_index_list[i + 1]]] = code_attr[label_index_list[i]:
                                                                                              label_index_list[i + 1],
                                                                                    0]
            cur_code = torch.unsqueeze(cur_code, dim=0)

            cur_dis = cos_distance(label_candidate_code[i], cur_code)
            # 只要0.5以上
            # cur_dis_thresh = torch.where(cur_dis < 0.5, cur_dis, 0)
            # cur_max = torch.argsort(cur_dis_thresh, dim=-1)
            cur_sort = torch.argsort(cur_dis, dim=-1)
            cur_ret = cur_dis[cur_sort[:5]]
            rets.append({"img_name": name, "value": {"label": label_candidate_words[i][label[i]],
                         "pred_top1": label_candidate_words[i][cur_sort[0].item()],
                         "pred_all": [label_candidate_words[i][j] for j in cur_sort],
                         "pred_top5_dis": cur_ret.numpy().tolist()}})

        return rets

    def accuracy(self, Damaged, code_attr, code_index, label, label_candidate_code):
        cur_dama = Damaged[0].detach().cpu().numpy() if Damaged[0] is not None else None
        label_dama = Damaged[1].detach().cpu().numpy()

        code_attr = code_attr.detach().cpu()

        code_index_num = code_index[0].detach().cpu().numpy()
        label_index_len = len(code_index_num)
        _, label_index_list = np.unique(code_index_num, return_index=True)
        label_index_list = np.append(label_index_list, label_index_len)
        integer_accuracy, dama_accuracy, all_accuracy = [], [], []

        for i, (l, l_c) in enumerate(zip(label, label_candidate_code)):
            component_dim = l_c.shape[-1]
            cur_code = torch.zeros(component_dim, dtype=torch.float32)
            cur_code[code_index[1, label_index_list[i]: label_index_list[i + 1]]] = code_attr[label_index_list[i]:
                                                                                              label_index_list[i + 1],
                                                                                    0]
            cur_code = torch.unsqueeze(cur_code, dim=0)

            cur_dis = cos_distance(label_candidate_code[i], cur_code)
            cur_max = torch.argmin(cur_dis, dim=-1)

            cur_acc = (l == cur_max).int().detach().cpu().item()
            all_accuracy.append(cur_acc)
            if label_dama[i] != 1:
                integer_accuracy.append(cur_acc)
            else:
                dama_accuracy.append(cur_acc)

        if cur_dama is not None:
            damaged_accuracy = (cur_dama == label_dama).tolist()
        else:
            damaged_accuracy = []
        return damaged_accuracy, integer_accuracy, dama_accuracy, all_accuracy


class Accuracy_adapt:
    def judge(self, in_put, target):
        ret = []
        for pred_cond, laebl in zip(in_put, target):
            pred_cond_numpy = pred_cond.detach().cpu().numpy()
            laebl_numpy = pred_cond.detach().cpu().numpy()

            pred = self.get_pred(pred_cond_numpy)

            pred_set = set(pred)
            label_set = set(laebl_numpy)

            union = label_set.union(pred_set)
            intersection = label_set.intersection(pred_set)

            ret.append(len(intersection) / len(union))
        return ret

    @staticmethod
    def get_pred(pred_cond, thresh=12):
        ret, num = [], 1
        for cur in pred_cond:
            if cur < thresh:
                num += 2
            ret.append(cur)

            if len(ret) >= num:
                break
        return ret
