# coding:utf-8
"""
Time: 2022/12/15 16:56
Author: eightyninth
File: data1.py
"""
import json
import os
import string
import csv
from cmath import phase

import jsonlines
import numpy as np
import torch
from numpy import roots
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image, ImageOps
from Teacher2 import teacher2
from sklearn.preprocessing import MinMaxScaler

class character2radical(Dataset):
     def __init__(self, root, mode, phase, transform=None):
     #def __init__(self,root,mode,phase,transform=None,radical_self_info="teacher"):

        super(character2radical, self).__init__()

        self.root = root
        #self.radical_self_info = radical_self_info

        # 数据增强
        if not transform:
            self.transform = transforms.Compose([
                transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761])
            ])
        else:
            self.transform = transform

        # 读取字符编码与部首维度
        csv_path = os.path.join(self.root, "hde.csv")
        json_path = os.path.join(self.root, "radical_classes.json")
        txt_path = os.path.join(self.root, mode, "{}.txt".format(phase))

        self.component_dict = {}
        with open(json_path, "r+") as json_file:
            component_dict = json.load(json_file)
        for k, v in component_dict.items():
            k = k.rstrip(string.digits)
            self.component_dict[k] = v

        self.character_code = {}
        feat_list = []
        self.component_equal_word = []
        self.component_in_word = [list() for _ in range(len(self.component_dict))]
        self.word_has_component = {}
        with open(csv_path, encoding="gbk") as csv_file:
            csv_data = csv.reader(csv_file)
            for row in csv_data:
                code = [float(c) for c in row[1:]]
                code_index = [idx for idx in range(len(code)) if code[idx] != 0]
                if len(code_index) <= 1:
                    self.component_equal_word.append(row[0])
                for c_idx in code_index:
                    self.component_in_word[c_idx].append(row[0])
                self.character_code[row[0]] = code
                self.word_has_component[row[0]] = code_index
                feat_list.append(code)

        self.img_paths = []
        with open(txt_path, "r+") as txt_file:
            for line in txt_file.readlines():
                self.img_paths.append(line.rstrip("\n").replace("\\", "/"))

        # graph
        character_array = np.array(feat_list, dtype=np.float32)
        character_num, component_num = character_array.shape

        # 对角为1的矩阵
        # x_component = torch.eye(component_num)
        # 部首自信息向量（改变结构和部件）
        diagonal_matrix = teacher2(csv_path)
        x_component = torch.from_numpy(diagonal_matrix).float()
        # 构建部首节点特征：可选择自信息或单位矩阵用于消融
        '''
        if self.radical_self_info == "teacher":
            diagonal_matrix = teacher2(csv_path)
            x_component = torch.from_numpy(diagonal_matrix).float()
        elif self.radical_self_info == "identity":
            x_component = torch.eye(component_num)
        elif self.radical_self_info in ("zeros", "none", None):
            x_component = torch.zeros(component_num, component_num)
        else:
            raise ValueError(f"Unsupported radical_self_info mode: {self.radical_self_info}")
        '''
        ######################
        # #train
        # # 汉字节点特征向量
        x_character = torch.zeros(character_num, component_num)
        edge_nonzero_start, edge_nonzero_end = np.nonzero(character_array)
        x_character[edge_nonzero_start, edge_nonzero_end] = 1.

        # test
        # 汉字节点特征向量
        # 从embeddings.csv读取数据
        # embeddings = []
        # with open('/home/amax/data/e_file/22wn/GNN2MLP/optimized_embeddings1.csv', 'r') as csvfile:
        #     reader = csv.reader(csvfile)
        #     for row in reader:
        #         float_row = [float(num) for num in row]
        #         embeddings.append(float_row)
        # embeddings = np.array(embeddings)
        # node2vec_embeddings = torch.from_numpy(embeddings).float()
        # #归一化
        # scaler = MinMaxScaler(feature_range=(0,1))
        # node2vec_embeddings_normalized = scaler.fit_transform(node2vec_embeddings.numpy())
        # node2vec_embeddings_normalized = torch.from_numpy(node2vec_embeddings_normalized).float()
        #
        #
        # # 查看张量形状（大小）
        # print("x_character shape:", x_character.shape)
        # print("node2vec_embeddings_normalized shape:", node2vec_embeddings_normalized.shape)
        #
        # # 查看张量范围（最小值和最大值）
        # print("\nx_character min:", torch.min(x_character).item(), "max:", torch.max(x_character).item())
        # print("node2vec_embeddings_normalized min:", torch.min(node2vec_embeddings_normalized).item(),
        #       "max:", torch.max(node2vec_embeddings_normalized).item())
        #
        # # 查看张量统计信息（可选）
        # print("\nx_character mean:", torch.mean(x_character).item(), "std:", torch.std(x_character).item())
        # print("node2vec_embeddings_normalized mean:", torch.mean(node2vec_embeddings_normalized).item(),
        #       "std:", torch.std(node2vec_embeddings_normalized).item())
        # # 检查维度兼容性，必要时调整
        # # if node2vec_embeddings.shape[1] != component_num:
        # #     node2vec_embeddings = node2vec_embeddings.reshape(character_num, component_num)
        # x_character = 0.7*x_character + 0.3*node2vec_embeddings_normalized
        # # # # # test结束

        self.x = torch.cat((x_component, x_character), dim=0)

        # print(x_component.shape)

        edge_nonzero_single_attr = character_array[edge_nonzero_start, edge_nonzero_end]
        edge_nonzero_start += component_num
        self.edge_attr = torch.from_numpy(
            np.expand_dims(np.hstack(
                (edge_nonzero_single_attr, edge_nonzero_single_attr)), axis=1))
        self.edge_index = torch.from_numpy(
            np.concatenate((edge_nonzero_start, edge_nonzero_end, edge_nonzero_end, edge_nonzero_start),
                           axis=0).reshape(2, -1)).long()

     def __len__(self):
        return len(self.img_paths)

     def __getitem__(self, idx):
        img_path = self.img_paths[idx]

        img_label = img_path.split("/")[-1]

        # word_dama_component.jpg
        word, dama, dama_component = img_label.split("_")
        dama = int(dama)
        dama_component = dama_component.split(".")[0]

        component_in = self.word_has_component[word].copy()
        if dama and dama_component in self.component_dict:
            component_in.remove(self.component_dict[dama_component])
        # 除结构维度,保留部件维度
        for i in range(12):
            if i in component_in:
                component_in.remove(i)

        img = Image.open(os.path.join(self.root, img_path))
        img = ImageOps.invert(img)
        img = self.transform(img)

        # 新增节点
        node_dim = len(self.component_dict)
        node = np.zeros(node_dim, dtype=np.float32)
        node[component_in] = 1.

        # 字符, 残损标志, 新增节点, 拥有部件对应维度, 图像, 对应编码
        return word, dama, node, component_in, img, self.character_code[word], img_label

     def collate_fn(self, batch):
        # 字符, 残损标志, 新增节点, 拥有部件对应维度, 图像, 对应编码
        # word, dama, node, component_in, img, self.character_code[word]
        words, damas, imgs, codes = [], [], [], []
        x_add, idx_add = [], []
        paths = []
        for word, dama, node, dims, img, code, path in batch:
            words.append(word)
            damas.append(dama)
            x_add.append(node)
            idx_add.append(dims)
            imgs.append(img)
            codes.append(code)
            paths.append(path)

        imgs = torch.stack(imgs)
        codes = torch.FloatTensor(codes)
        x_add = torch.FloatTensor(x_add)
        damas = torch.LongTensor(damas)
        # 图像, 残损标志, 真实结果, 对应编码, graph相关,
        return imgs, damas, words, (codes, paths), (self.x, x_add), (self.edge_index, idx_add), \
               self.edge_attr, self.component_in_word, self.word_has_component, self.character_code


class CTWDataset(Dataset):
    def __init__(self, root_path, phase, transform=None):
        super(CTWDataset, self).__init__()

        self.phase = phase

        # 数据增强
        if not transform:
            self.transform = transforms.Compose([
                transforms.Resize(size=[96, 96]),
                transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761])
            ])
        else:
            self.transform = transform

        # 读取字符编码与部首维度
        csv_path = os.path.join(root_path, "annotation/", "hde.csv")
        json_path = os.path.join(root_path, "annotation/", "radical_classes.json")
        # csv_path = os.path.join(root_path,  "hde.csv")
        # json_path = os.path.join(root_path,  "radical_classes.json")

        self.component_dict = {}
        with open(json_path, "r+") as json_file:
            component_dict = json.load(json_file)
        for k, v in component_dict.items():
            k = k.rstrip(string.digits)
            self.component_dict[k] = v

        self.character_code = {}
        feat_list = []
        self.component_equal_word = []
        self.component_in_word = [list() for _ in range(len(self.component_dict))]
        self.word_has_component = {}
        with open(csv_path, encoding="gbk") as csv_file:
            csv_data = csv.reader(csv_file)
            for row in csv_data:
                code = [float(c) for c in row[1:]]
                code_index = [idx for idx in range(len(code)) if code[idx] != 0]
                if len(code_index) <= 1:
                    self.component_equal_word.append(row[0])
                for c_idx in code_index:
                    self.component_in_word[c_idx].append(row[0])
                self.character_code[row[0]] = code
                self.word_has_component[row[0]] = code_index
                feat_list.append(code)

        if self.phase == "train":
            self.img_root = os.path.join(root_path, "train_char/")
            label_path = os.path.join(root_path, "annotation/", "train_char.jsonl")
        elif self.phase == "val":
            self.img_root = os.path.join(root_path, "val_char/")
            label_path = os.path.join(root_path, "annotation/", "val_char.jsonl")
        else:
            NotImplementedError("{} phase in this dataset not use.".format(self.phase))

        self.img_paths = []
        with open(label_path, "r+") as data_file:
            data_data = jsonlines.Reader(data_file)
            for data in data_data:
                img_name = data["img_name"]
                img_id = data["img_id"]
                img_label = data["text"]
                self.img_paths.append({"img_name": img_name, "img_id": img_id, "img_text": img_label})

        # graph
        character_array = np.array(feat_list, dtype=np.float32)
        character_num, component_num = character_array.shape

        # 对角为1的矩阵
        x_component = torch.eye(component_num)
        # 部首自信息向量（改变结构和部件）
        # diagonal_matrix = teacher2(csv_path)
        # x_component = torch.from_numpy(diagonal_matrix).float()
        ######################
        # #train
        # # 汉字节点特征向量
        x_character = torch.zeros(character_num, component_num)
        edge_nonzero_start, edge_nonzero_end = np.nonzero(character_array)
        x_character[edge_nonzero_start, edge_nonzero_end] = 1.

        # test
        # # 汉字节点特征向量
        # # 从embeddings.csv读取数据
        embeddings = []
        with open('/home/amax/data/e_file/22wn/GNN2MLP/optimized_embeddings1.csv', 'r') as csvfile:
            reader = csv.reader(csvfile)
            for row in reader:
                float_row = [float(num) for num in row]
                embeddings.append(float_row)
        embeddings = np.array(embeddings)
        node2vec_embeddings = torch.from_numpy(embeddings).float()
        # 归一化
        scaler = MinMaxScaler(feature_range=(0, 1))
        node2vec_embeddings_normalized = scaler.fit_transform(node2vec_embeddings.numpy())
        node2vec_embeddings_normalized = torch.from_numpy(node2vec_embeddings_normalized).float()

        # 查看张量形状（大小）
        print("x_character shape:", x_character.shape)
        print("node2vec_embeddings_normalized shape:", node2vec_embeddings_normalized.shape)

        # 查看张量范围（最小值和最大值）
        print("\nx_character min:", torch.min(x_character).item(), "max:", torch.max(x_character).item())
        print("node2vec_embeddings_normalized min:", torch.min(node2vec_embeddings_normalized).item(),
              "max:", torch.max(node2vec_embeddings_normalized).item())

        # 查看张量统计信息（可选）
        print("\nx_character mean:", torch.mean(x_character).item(), "std:", torch.std(x_character).item())
        print("node2vec_embeddings_normalized mean:", torch.mean(node2vec_embeddings_normalized).item(),
              "std:", torch.std(node2vec_embeddings_normalized).item())

        # 检查维度兼容性，必要时调整
        if node2vec_embeddings.shape[1] != component_num:
            node2vec_embeddings_normalized = node2vec_embeddings_normalized.reshape(character_num, component_num)
        x_character = x_character + node2vec_embeddings_normalized


        # ##x_character = node2vec_embeddings
        # test结束
        self.x = torch.cat((x_component, x_character), dim=0)
        edge_nonzero_single_attr = character_array[edge_nonzero_start, edge_nonzero_end]
        edge_nonzero_start += component_num
        self.edge_attr = torch.from_numpy(
            np.expand_dims(np.hstack(
                (edge_nonzero_single_attr, edge_nonzero_single_attr)), axis=1))
        self.edge_index = torch.from_numpy(
            np.concatenate((edge_nonzero_start, edge_nonzero_end, edge_nonzero_end, edge_nonzero_start),
                           axis=0).reshape(2, -1)).long()

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        dict_ = self.img_paths[idx]

        img_name, img_id, word = dict_["img_name"], dict_["img_id"], dict_["img_text"]

        dama = 0
        dama_component = None

        component_in = self.word_has_component[word].copy()
        if dama and dama_component in self.component_dict:
            component_in.remove(self.component_dict[dama_component])

        # 除结构维度,保留部件维度
        for i in range(12):
            if i in component_in:
                component_in.remove(i)

        img_path = os.path.join(self.img_root, img_name)
        img = Image.open(img_path)
        img = self.transform(img)

        # 新增节点
        node_dim = len(self.component_dict)
        node = np.zeros(node_dim, dtype=np.float32)
        node[component_in] = 1.

        # 字符, 残损标志, 新增节点, 拥有部件对应维度, 图像, 对应编码
        return word, dama, node, component_in, img, self.character_code[word], img_name

    def collate_fn(self, batch):
        # 字符, 残损标志, 新增节点, 拥有部件对应维度, 图像, 对应编码
        # word, dama, node, component_in, img, self.character_code[word]
        words, damas, imgs, codes = [], [], [], []
        x_add, idx_add = [], []
        paths = []
        for word, dama, node, dims, img, code, path in batch:
            words.append(word)
            damas.append(dama)
            x_add.append(node)
            idx_add.append(dims)
            imgs.append(img)
            codes.append(code)
            paths.append(path)

        imgs = torch.stack(imgs)
        codes = torch.FloatTensor(codes)
        x_add = torch.FloatTensor(x_add)
        damas = torch.LongTensor(damas)
        # 图像, 残损标志, 真实结果, 对应编码, graph相关,
        return imgs, damas, words, (codes, paths), (self.x, x_add), (self.edge_index, idx_add), \
               self.edge_attr, self.component_in_word, self.word_has_component, self.character_code
