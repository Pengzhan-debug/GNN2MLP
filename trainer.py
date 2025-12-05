# coding:utf-8
"""
Time: 2022/12/14 16:32
Author: eightyninth
File: Trainer.py
"""
import torch
import numpy as np
from data import *
from torch.utils.data import DataLoader
from alive_progress import alive_bar
from tqdm import tqdm
from model import *
from criterion1 import Criterion
from util import *
from torch.utils.tensorboard import SummaryWriter
from model import DynamicGrape


class Trainer:
    def __init__(self, config):
        # device
        if "device" in config and config.device == "cuda" and torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

        # seed
        if "seed" in config:
            torch.manual_seed(config.seed)
            np.random.seed(config.seed)
            if device == "cuda":
                torch.cuda.manual_seed_all(config.seed)
                torch.backends.benchmark = True

        # self
        self.save_path = config.save_model
        self.save_result = config.save_result
        self.vis_path = config.save_vis
        self.device = device
        self.hyper_param = config.hyperparams
        self.lr = config.optim.learning_rate

        self.data = config.dataset
        self.model = DynamicGrape(config.model).to(self.device)

        # #打印模型参数
        # print(" initialized model parameters")
        # for name,param in self.model.named_parameters():
        #     print(f"Layer:{name},mean:{param.data.mean().item()},Std:{param.data.std().item()}")

        # resume
        if self.hyper_param.resume != "":
            self.start_epoch = self.load_model(self.hyper_param.resume)
        else:
            self.start_epoch = 0

        self.criterion = Criterion(config.criterion)
        self.sche, self.optim = build_optimizer(config.optim, self.start_epoch, self.get_param())

        if self.hyper_param.visualization:
            self.vis = SummaryWriter(log_dir=config.save_vis)
            self.tags = ["lr", "train_damaged", "train_hde_pred", "train_feat_recover",
                         "train_edges_recover", "val_hde_pred_mse", "val_hde_pred_l1",
                         "val_feat_recover_mse", "val_feat_recover_l1", "val_edges_recover_mse", "val_edges_recover_l1"]
        # edges_recover
        self.best_l1 = float("inf")
        self.best_mse = float("inf")
        self.best_accuracy = 0.

    def get_param(self):
        return list(self.model.parameters())

    def train(self):
        # data
        train_data = self.select_data(phase="train")
        val_data = self.select_data(phase="val")

        # train
        for ep in range(self.start_epoch, self.hyper_param.epochs):
            self.train_one_epoch(ep, train_data)
            #这段代码主要用于训练模型，并在每个周期结束后评估模型在验证集上的性能。如果发现性能提升，会保存模型，并记录最佳性能指标的值。
            cur_mse, cur_l1, cur_damaged_accuracy, cur_dama_accuracy, cur_integer_accuracy, cur_all_accuracy = self.evaluate(
                ep, val_data)
            print("\rVal {:>4d} edge mse: {:>5.4f} edge l1: {:>5.4f} damaged accuracy: {:>5.4%}"
                  " dama sample accuracy: {:>5.4%} integer sample accuracy: {:>5.4%} all sample accuracy: "
                  "{:>5.4%}".format(ep, cur_mse, cur_l1, cur_damaged_accuracy, cur_dama_accuracy,
                                    cur_integer_accuracy, cur_all_accuracy))

            if cur_mse < self.best_mse:
                self.save_model(ep, "loss_mse")
                self.best_mse = cur_mse
            if cur_l1 < self.best_l1:
                self.save_model(ep, "loss_mae")
                self.best_l1 = cur_l1
            if cur_all_accuracy > self.best_accuracy:
                self.save_model(ep, "accuracy")
                self.best_accuracy = cur_all_accuracy

    def val(self):
        # data
        val_data = self.select_data(phase="val")
        val_mse, val_l1, val_damaged_accuracy, val_dama_accuracy, val_integer_accuracy, val_all_accuracy = self.evaluate(
            self.start_epoch, val_data)
        print("\rVal edge mse: {:>5.4f} edge l1: {:>5.4f} damaged accuracy: {:>5.4%}"
              " dama sample accuracy: {:>5.4%} integer sample accuracy: {:>5.4%} all sample accuracy: "
              "{:>5.4%}".format(val_mse, val_l1, val_damaged_accuracy, val_dama_accuracy,
                                val_integer_accuracy, val_all_accuracy))
        if self.data.name == "hde-405":
            test_data = self.select_data(phase="test")
            test_mse, test_l1, test_damaged_accuracy, test_dama_accuracy, test_integer_accuracy, test_all_accuracy = self.evaluate(
                self.start_epoch, test_data)
            print("\rTest edge mse: {:>5.4f} edge l1: {:>5.4f} damaged accuracy: {:>5.4%}"
                  " dama sample accuracy: {:>5.4%} integer sample accuracy: {:>5.4%} all sample accuracy: "
                  "{:>5.4%}".format(test_mse, test_l1, test_damaged_accuracy, test_dama_accuracy,
                                    test_integer_accuracy, test_all_accuracy))


    def show(self, data):
        self.model.eval()
        rets = []
        with tqdm(total=len(data)) as bar:
            # imgs, damas, words, codes, (self.x, x_add), (self.edge_index, idx_add), self.edge_attr, self.component_in_word, self.word_has_component, self.character_code
            for idx, (imgs, damas, words, codes, xs, edges_idx, edge_attr, component_in_word, word_has_component,
                      character_code) in enumerate(data):
                # device
                imgs = imgs.to(self.device)

                # forward
                isDamaged, hde_pred, feats, X, code_index, label, label_candidate_word, label_candidate_code, mlp_output= self.model(
                    imgs, xs,
                    edges_idx,
                    edge_attr,
                    words,
                    component_in_word,
                    word_has_component,
                    character_code)

                ret = self.criterion.results(codes[-1], X[0], code_index, label, label_candidate_code, label_candidate_word)
                rets.extend(ret)
                bar.update()
        return rets

    def test(self):

        val_data = self.select_data(phase="val")
        val_ret = self.show(val_data)
        self.save_results("val", val_ret)

        if self.data.name == "hde-405":
            test_data = self.select_data(phase="test")
            test_ret = self.show(test_data)
            self.save_results("test", test_ret)

        if self.data.name == "hde-405":
            test_data = self.select_data(phase="test")
            test_mse, test_l1, test_damaged_accuracy, test_dama_accuracy, test_integer_accuracy, test_all_accuracy = self.evaluate(
                self.start_epoch, test_data)
            print("\rTest edge mse: {:>5.4f} edge l1: {:>5.4f} damaged accuracy: {:>5.4%}"
                  " dama sample accuracy: {:>5.4%} integer sample accuracy: {:>5.4%} all sample accuracy: "
                  "{:>5.4%}".format(test_mse, test_l1, test_damaged_accuracy, test_dama_accuracy,
                                    test_integer_accuracy, test_all_accuracy))

    def train_one_epoch(self, epoch, data):
        self.model.train()
        # tqdm是一个Python的进度条库，用于在循环中显示进度条。total = len(data)
        # 设置进度条的总步数为 data的长度。
        with tqdm(total=len(data)) as bar:
            # imgs, damas, words, codes, (self.x, x_add), (self.edge_index, idx_add), self.edge_attr, self.component_in_word, self.word_has_component, self.character_code
            for idx, (imgs, damas, words, codes, xs, edges_idx, edge_attr, component_in_word, word_has_component,
                      character_code) in enumerate(data):
                # init
                self.optim.zero_grad()
                # 在每个迭代开始时，将模型参数的梯度归零，以准备计算新的梯度。
                # device
                imgs = imgs.to(self.device)

                # 这段代码是对模型进行训练的一个循环，在每个epoch中，它从数据集中获取样本，对模型进行前向传播并计算损失，然后通过反向传播更新模型的参数
                #模型的输入
                # forward
                isDamaged, hde_pred, feats, X, code_index, label, label_candidate_word, label_candidate_code, \
                mlp_output, x_embed, X_mlp_imputation, x_embed2,X_gnn_imputation ,x_embed1,x_embed3= self.model(
                    imgs, xs,
                    edges_idx,
                    edge_attr,
                    words,
                    component_in_word,
                    word_has_component,
                    character_code,
                    )

                # backward
                loss_damaged, loss_hdePred, loss_featRecover, loss_edgeRecover, loss_mlp1,loss_mlp2,loss_mlp3, loss_mlp_impute = self.criterion.loss(
                    (isDamaged, damas) if isDamaged is not None else None,  # ce
                    (hde_pred, codes) if hde_pred is not None else None,  # mse
                    feats if feats is not None else None,  # mse
                    X,  # mse
                    (mlp_output, x_embed1),
                    (mlp_output, x_embed2),  # mse
                    (mlp_output, x_embed3),
                    (X_gnn_imputation, X_mlp_imputation))  # mse

                loss = 2*(0.8 * loss_damaged +  loss_hdePred + loss_featRecover + loss_edgeRecover )+ 0.5*(0*loss_mlp1 + 0*loss_mlp2 + loss_mlp3+  loss_mlp_impute)


                loss.backward()
                # 这一行是反向传播的开始，它会计算损失相对于模型参数的梯度。

                print("loss_mlp",loss_mlp1)
                print("loss_mlp", loss_mlp2)
                print("loss_mlp", loss_mlp3)
                print("loss_mlp_impute",loss_mlp_impute)
                print("loss_mlp", loss_mlp1.requires_grad)
                print("loss_mlp_impute requires", loss_mlp_impute.requires_grad)
                # # optim
                self.optim.step()
                # 优化器执行一步参数更新，利用梯度下降的方法来更新模型的权重，使损失函数最小化。
                if self.sche:
                    self.sche.step()
                # vis
                # ["lr", "train_damaged", "train_hde_pred", "train_feat_recover",
                # "train_edges_recover", "val_hde_pred_mse", "val_hde_pred_l1",
                # "val_feat_recover_mse", "val_feat_recover_l1", "val_edges_recover_mse", "val_edges_recover_l1"]
                if self.vis:
                    if self.sche:
                        self.vis.add_scalar(self.tags[0], self.sche.get_last_lr()[0], epoch * len(data) + idx)
                    if loss_damaged.__class__ == "torch.Tensor":
                        self.vis.add_scalar(self.tags[1], loss_damaged.detach().cpu().item(), epoch * len(data) + idx)
                    if loss_hdePred is not None:
                        self.vis.add_scalar(self.tags[2], loss_hdePred.detach().cpu().item(), epoch * len(data) + idx)
                    if loss_featRecover is not None:
                        self.vis.add_scalar(self.tags[3], loss_featRecover.detach().cpu().item(),
                                            epoch * len(data) + idx)
                    if loss_edgeRecover is not None:
                        self.vis.add_scalar(self.tags[4], loss_edgeRecover.detach().cpu().item(),
                                            epoch * len(data) + idx)

                bar_desc = "Train {:>4d} {} / {}".format(epoch, idx, len(data))

                if loss.__class__.__name__ == "Tensor":
                    bar_desc += " loss: {:>5.4f}".format(loss.detach().cpu().item())
                if loss_damaged.__class__.__name__ == "Tensor":
                    bar_desc += " damaged loss: {:>5.4f}".format(loss_damaged.detach().cpu().item())
                if loss_hdePred.__class__.__name__ == "Tensor":
                    bar_desc += " hde pred loss: {:>5.4f}".format(loss_hdePred.detach().cpu().item())
                if loss_featRecover.__class__.__name__ == "Tensor":
                    bar_desc += " feat recover loss: {:>5.4f}".format(loss_featRecover.detach().cpu().item())
                if loss_edgeRecover.__class__.__name__ == "Tensor":
                    bar_desc += " edge pred loss: {:>5.4f}".format(loss_edgeRecover.detach().cpu().item())
                if loss_mlp1.__class__.__name__ == "Tensor":
                    bar_desc += " mlp loss1: {:>5.4f}".format(loss_mlp1.detach().cpu().item())
                if loss_mlp2.__class__.__name__ == "Tensor":
                    bar_desc += " mlp loss2: {:>5.4f}".format(loss_mlp2.detach().cpu().item())
                if loss_mlp3.__class__.__name__ == "Tensor":
                    bar_desc += " mlp loss3: {:>5.4f}".format(loss_mlp3.detach().cpu().item())
                if loss_mlp_impute.__class__.__name__ == "Tensor":
                    bar_desc += " mlp_impute loss: {:>5.4f}".format(loss_mlp_impute.detach().cpu().item())
                bar.set_description(bar_desc)
                bar.update()

    def evaluate(self, epoch, data):
        self.model.eval()

        # for save
        edges_mse_list, edges_l1_list = [], []
        # for need params
        damaged_accuracy_list, integer_accuracy_list, dama_accuracy_list, all_accuracy_list = [], [], [], []

        with tqdm(total=len(data)) as bar:
            # imgs, damas, words, codes, (self.x, x_add), (self.edge_index, idx_add), self.edge_attr, self.component_in_word, self.word_has_component, self.character_code
            for idx, (imgs, damas, words, codes, xs, edges_idx, edge_attr, component_in_word, word_has_component,
                      character_code) in enumerate(data):
                # device
                imgs = imgs.to(self.device)

                # forward
                # train

                isDamaged, hde_pred, feats, X, code_index, label, label_candidate_word, label_candidate_code, \
                mlp_output, x_embed, X_mlp_imputation, x_embed2, X_gnn_imputation ,x_embed1,x_embed3= self.model(
                    imgs, xs,
                    edges_idx,
                    edge_attr,
                    words,
                    component_in_word,
                    word_has_component,
                    character_code,
                )

                #test
                # isDamaged, hde_pred, feats, X, code_index, label, label_candidate_word, label_candidate_code, mlp_output = self.model(
                #     imgs, xs,
                #     edges_idx,
                #     edge_attr,
                #     words,
                #     component_in_word,
                #     word_has_component,
                #     character_code,
                # )
                # criterion
                hde_pred_mse, hde_pred_l1, feat_recover_mse, feat_recover_l1, edges_recover_mse_list, edges_recover_l1_list, \
                edges_recover_mse, edges_recover_l1 = self.criterion.val_params(
                    (hde_pred, codes) if hde_pred is not None else None,
                    feats if feats is not None else None, X)

                if isDamaged is not None:
                    isDamagedSoftmax = F.softmax(isDamaged, dim=1)
                    isDamagedSoftMax = torch.argmax(isDamagedSoftmax, dim=1)

                damaged_accuracy, integer_accuracy, dama_accuracy, all_accuracy = self.criterion.accuracy(
                    (isDamagedSoftMax, damas) if isDamaged is not None else (None, damas),
                    X[0], code_index, label, label_candidate_code)

                # vis
                # ["lr", "train_damaged", "train_hde_pred", "train_feat_recover",
                # "train_edges_recover", "val_hde_pred_mse", "val_hde_pred_l1",
                # "val_feat_recover_mse", "val_feat_recover_l1", "val_edges_recover_mse", "val_edges_recover_l1"]
                if self.vis:
                    self.vis.add_scalar(self.tags[5], hde_pred_mse, epoch * len(data) + idx)
                    self.vis.add_scalar(self.tags[6], hde_pred_l1, epoch * len(data) + idx)
                    self.vis.add_scalar(self.tags[7], feat_recover_mse, epoch * len(data) + idx)
                    self.vis.add_scalar(self.tags[8], feat_recover_l1, epoch * len(data) + idx)
                    self.vis.add_scalar(self.tags[9], edges_recover_mse, epoch * len(data) + idx)
                    self.vis.add_scalar(self.tags[10], edges_recover_l1, epoch * len(data) + idx)

                edges_mse_list.extend(edges_recover_mse_list)
                edges_l1_list.extend(edges_recover_l1_list)
                damaged_accuracy_list.extend(damaged_accuracy)
                integer_accuracy_list.extend(integer_accuracy)
                dama_accuracy_list.extend(dama_accuracy)
                all_accuracy_list.extend(all_accuracy)

                bar.set_description(
                    "Val {:>4d} {} / {} edge mse: {:>5.4f} edge l1: {:>5.4f} damaged accuracy: {:>5.4%}"
                    " dama sample accuracy: {:>5.4%} integer sample accuracy: {:>5.4%} all sample accuracy: "
                    "{:>5.4%}".format(epoch, idx, len(data),
                                      np.mean(edges_mse_list),
                                      np.mean(edges_l1_list),
                                      np.mean(damaged_accuracy),
                                      np.mean(dama_accuracy),
                                      np.mean(integer_accuracy),
                                      np.mean(all_accuracy)))
                bar.update()

        cur_edges_mse = np.mean(edges_mse_list)
        cur_edges_l1 = np.mean(edges_l1_list)
        cur_damaged_accuracy = np.mean(damaged_accuracy_list)
        cur_integer_accuracy = np.mean(integer_accuracy_list)
        cur_dama_accuracy = np.mean(dama_accuracy_list)
        cur_all_accuracy = np.mean(all_accuracy_list)

        return cur_edges_mse, cur_edges_l1, cur_damaged_accuracy, cur_dama_accuracy, cur_integer_accuracy, cur_all_accuracy

    def select_data(self, phase):
        if self.data.name == "hde-405":
           data = character2radical(self.data.path, self.data.mode, phase)
           #radical_self_info = getattr(self.data,"radical_self_info","teacher")
           #data = character2radical(self.data.path,self.data.mode,phase,radical_self_info=radical_self_info)
        elif self.data.name == "ctw":
            data = CTWDataset(self.data.path, phase)
        else:
            raise NotImplementedError("The Project not support {} dataset.".format(self.data.name))

        #打印数据集大小以确认数据加载正确
        print(f"Data loaded for phase {phase}:{len(data)} samples")

        # dataloader
        data_loader = DataLoader(data, batch_size=self.data.batch_size, shuffle=True if phase == "train" else False,
                                 collate_fn=data.collate_fn)
        return data_loader

    def load_model(self, param_path):
        print("Loading from {}.".format(param_path))
        state_dict = torch.load(param_path)
        self.model.load_state_dict(state_dict["model"])
        epoch = state_dict["epoch"]
        print("Loading Finish.")
        # # 打印模型参数
        # for name, param in self.model.named_parameters():
        #     print(f"Layer:{name},mean:{param.data.mean().item()},Std:{param.data.std().item()}")

        return epoch



    def save_model(self, epoch, mode):
        save_path = os.path.join("./{}/".format(self.model.__class__.__name__), self.save_path)
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        lr = self.sche.get_last_lr()[0] if self.sche else self.lr
        save_path = os.path.join(save_path, "{}_{}.pth".format(mode, epoch))
        print("Saveing {} to {}".format(self.model.__class__.__name__, save_path))
        state_dict = {
            "lr": lr,
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optim.state_dict()
        }
        torch.save(state_dict, save_path)

    def save_results(self, phase, rets):
        if not os.path.exists(self.save_result):
            os.makedirs(self.save_result)
        with open(os.path.join(self.save_result, "{}_results.json".format(phase)), "w") as f:
            json.dump(rets, f, indent=4)
