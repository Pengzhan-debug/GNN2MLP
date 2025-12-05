# coding:utf-8
"""
Time: 2022/12/17 17:11
Author: eightyninth
File: model.py
"""
from torch import nn
from torchvision.models import resnet18
from torch.nn import Parameter
import torch
import torch.nn.functional as F
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.data import Data
import numpy as np
import torch.optim as optim


def get_activation(activation):
    if activation == "relu":
        return nn.ReLU()
    elif activation == "prelu":
        return nn.PReLU()
    elif activation == "softmax":
        return nn.Softmax()
    elif activation == "tanh":
        return nn.Tanh()
    elif not activation or activation == "None":
        return nn.Identity()
    else:
        raise NotImplementedError


class Backbone(nn.Module):
    def __init__(self, config):
        super(Backbone, self).__init__()

        if config.type == "resnet18":
            self.extractor = resnet18(pretrained=False)

        if config.pretrained:
            self.extractor.load_state_dict(torch.load(config.pretrained), strict=True)

    def forward(self, x):

        x = self.extractor.conv1(x)
        x = self.extractor.bn1(x)
        x = self.extractor.relu(x)
        x = self.extractor.maxpool(x)
        x = self.extractor.layer1(x)
        x = self.extractor.layer2(x)
        x = self.extractor.layer3(x)
        x = self.extractor.layer4(x)
        x = self.extractor.avgpool(x)
        return torch.squeeze(x)


class Linear(nn.Module):
    def __init__(self, config):
        super(Linear, self).__init__()

        self.W = nn.Parameter(torch.randn(config.in_channel, config.out_channel), requires_grad=True)
        # 定义可训练参数W（模型需要学习），权重矩阵
        self.drop = nn.Dropout(config.dropout)
        self.active = get_activation(config.activation)

        self.init_params()

    def init_params(self):
        nn.init.normal_(self.W)

    def forward(self, code):
        pred = torch.matmul(code, self.W)
        recover = torch.matmul(pred, self.W.T)

        pred = self.active(self.drop(pred))
        # recover = self.active(self.drop(recover))
        recover = self.drop(recover)

        return pred, recover


class GnnModel(nn.Module):
    def __init__(self, config):
        super(GnnModel, self).__init__()
        self.dropout = config.dropout
        self.concat_states = config.concat_states
        self.activation = config.activation
        self.model_type = config.type.split("_")
        # 初始化GNN模型
        self._build_model()
        self.layers = len(self.model_type)

        if not config.norm_embs:
            self.norm_embs = [True] * self.layers
        else:
            self.norm_embs = list(map(bool, config.norm_embs.split("_")))
        if not config.node_post_mlp:
            self.node_post = [config.hidden_node]
        else:
            self.node_post = list(map(int, config.node_post_mlp.split("_")))

        self.convs = self.build_convs(config.init_node, config.init_edge, config.hidden_node,
                                      config.hidden_edge, config.edge_mode, config.type, config.aggregation)
        if config.concat_states:
            self.node_post_mlp = self.build_node_post_mlp(int(config.hidden_node * self.layers),
                                                          int(config.hidden_node * self.layers))
        else:
            self.node_post_mlp = self.build_node_post_mlp(config.hidden_node, config.hidden_node)

        self.edge_update_mlps = self.build_edge_update_mlps(config.hidden_node, config.init_edge, config.hidden_edge)

    def _build_model(self):
        # 根据 self.model_type 构建 GNN 模型
        if self.model_type == ["EGSAGE", "EGSAGE"]:
            # 构建两层 GNN 模型
            pass
        elif self.model_type == ["EGSAGE", "EGSAGE", "EGSAGE"]:
            # 构建三层 GNN 模型
            pass
        elif self.model_type == ["EGSAGE"]:
            # 构建一层 GNN 模型
            pass
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

    def forward(self, x, edge_attr, edge_index,model_type):
        if model_type is not None:
            self.model_type = model_type
            self._build_model()  # 重新构建模型
            # 根据 self.model_type 处理不同的 GNN 类型
        if self.model_type == ["EGSAGE", "EGSAGE"]:
            # 处理两层 GNN 类型
            pass
        elif self.model_type == ["EGSAGE"]:
            # 处理两层 GNN 类型
            pass
        elif self.model_type == ["EGSAGE", "EGSAGE", "EGSAGE"]:
            # 处理三层 GNN 类型
            pass
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")


        if self.concat_states:
            concat_x = []
        for l, (conv_name, conv) in enumerate(zip(self.model_type, self.convs)):
            if conv_name == "EGSAGE":
                x = conv(x, edge_attr, edge_index)
            else:
                x = conv(x, edge_index)
            if self.concat_states:
                concat_x.append(x)
            edge_attr = self.update_edge_attr(x, edge_attr, edge_index, self.edge_update_mlps[l])
        if self.concat_states:
            x = torch.cat(concat_x, 1)
        x = self.node_post_mlp(x)
        return x

    def update_edge_attr(self, x, edge_attr, edge_index, mlp):
        x_i = x[edge_index[0], :]
        x_j = x[edge_index[1], :]
        edge_attr = mlp(torch.cat((x_i, x_j, edge_attr), dim=-1))
        return edge_attr

    def build_edge_update_mlps(self, node_dim, edge_in, edge_hid):
        edge_update_mlps = nn.ModuleList()
        edge_update_mlp = nn.Sequential(
            nn.Linear(node_dim + node_dim + edge_in, edge_hid),
            get_activation(self.activation)
        )
        edge_update_mlps.append(edge_update_mlp)
        for l in range(1, self.layers):
            edge_update_mlp = nn.Sequential(
                nn.Linear(node_dim + node_dim + edge_hid, edge_hid),
                get_activation(self.activation)
            )
            edge_update_mlps.append(edge_update_mlp)
        return edge_update_mlps

    def build_node_post_mlp(self, in_dim, out_dim, ):
        if 0 in self.node_post:
            return get_activation('none')
        else:
            layers = []
            for hidden_dim in self.node_post:
                layer = nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    get_activation(self.activation),
                    nn.Dropout(self.dropout)
                )
                layers.append(layer)
                in_dim = hidden_dim
            layer = nn.Linear(in_dim, out_dim)
            layers.append(layer)
            return nn.Sequential(*layers)

    def build_convs(self, init_node, init_edge, hidden_node, hidden_edge, edge_mode, model_type, aggr):
        convs = nn.ModuleList()
        conv = self.build_conv_model(model_type[0], init_node, hidden_node, init_edge, edge_mode, self.norm_embs[0],
                                     aggr)
        convs.append(conv)
        # 构建3层图神经网络
        for l in range(1, self.layers):
            conv = self.build_conv_model(model_type[l], hidden_node, hidden_node, hidden_edge, edge_mode,
                                         self.norm_embs[l], aggr)
            convs.append(conv)
        return convs

    def build_conv_model(self, model_type, in_node, out_node, in_edge, edge_mode, norm_emb, aggr):
        """
        目前只有添加边嵌入的GraphSAGE
        """
        # if model_type == "EGSAGE":
        return EGSAGE(in_node, out_node, in_edge, edge_mode, self.activation, norm_emb, aggr)


class EGSAGE(MessagePassing):
    # MessagePassing是PYG中定义图神经网络层的基类
    def __init__(self, in_channels, out_channels, edge_channels, edge_mode, activation, norm_emb, aggr):
        super(EGSAGE, self).__init__(aggr=aggr)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.edge_channels = edge_channels
        self.edge_mode = edge_mode
        # 聚合
        if edge_mode == 0:  # 做注意力处理
            self.message_lin = nn.Linear(in_channels, out_channels)
            self.attention_lin = nn.Linear(2 * in_channels + edge_channels, 1)
        elif edge_mode == 1:  # 直接拼接邻域节点和边
            self.message_lin = nn.Linear(in_channels + edge_channels, out_channels)
        elif edge_mode == 2:  # 直接拼接根节点，邻域节点和边
            self.message_lin = nn.Linear(2 * in_channels + edge_channels, out_channels)
        elif edge_mode == 3:  # 同样直接拼接根节点，邻域节点和边, 不同的是作2-MLP
            self.message_lin = nn.Sequential(
                nn.Linear(2 * in_channels + edge_channels, out_channels),
                get_activation(activation),
                nn.Linear(out_channels, out_channels)
            )
        # 得到新的节点嵌入
        self.agg_lin = nn.Linear(in_channels + out_channels, out_channels)

        self.message_activation = get_activation(activation)
        self.update_activation = get_activation(activation)
        self.norm_emb = norm_emb

    def forward(self, x, edge_attr, edge_index):
        num_nodes = x.size(0)
        return self.propagate(edge_index, x=x, edge_attr=edge_attr, size=(num_nodes, num_nodes))

    def message(self, x_i, x_j, edge_attr, edge_index, size):
        if self.edge_mode == 0:  # 做注意力处理
            attention = self.attention_lin(torch.cat((x_i, x_j, edge_attr), dim=-1))
            m_j = attention * self.message_activation(self.message_lin(x_j))
        elif self.edge_mode == 1:  # 直接拼接邻域节点和边
            m_j = torch.cat((x_j, edge_attr), dim=-1)
            m_j = self.message_activation(self.message_lin(m_j))
        elif self.edge_mode == 2 or self.edge_mode == 3:  # 直接拼接根节点，邻域节点和边  # 同样直接拼接根节点，邻域节点和边, 不同的是作2-MLP
            m_j = torch.cat((x_i, x_j, edge_attr), dim=-1)
            m_j = self.message_activation(self.message_lin(m_j))
        return m_j

    def update(self, aggr_out, x):
        aggr_out = self.update_activation(self.agg_lin(torch.cat((aggr_out, x), dim=-1)))
        if self.norm_emb:
            aggr_out = F.normalize(aggr_out, p=2, dim=-1)
        return aggr_out


class MLPNet(nn.Module):
    def __init__(self, config):
        super(MLPNet, self).__init__()
        if config.imputation.hidden == "":
            hiddens = []
        else:
            hiddens = list(map(int, config.imputation.hidden.split("_")))

        if config.gnn.concat_states:
            in_dim = config.gnn.hidden_node * len(list(config.gnn.type.split("_"))) * 2
        else:
            in_dim = config.gnn.hidden_node * 2

        layers = nn.ModuleList()

        for hidden in hiddens:
            layer = nn.Sequential(
                nn.Linear(in_dim, hidden),
                get_activation(config.imputation.activation),
                nn.Dropout(config.imputation.dropout)
            )
            layers.append(layer)
            in_dim = hidden
        layer = nn.Sequential(
            nn.Linear(in_dim, config.imputation.output),
            get_activation(config.imputation.output_activation)
        )
        layers.append(layer)
        self.layers = layers

    def forward(self, inputs):
        if torch.is_tensor(inputs):
            inputs = [inputs]
        input_var = torch.cat(inputs, -1)
        for layer in self.layers:
            input_var = layer(input_var)
        return input_var


class DynamicGrape(nn.Module):
    def __init__(self, config):
        super(DynamicGrape, self).__init__()

        self.all_modules = config.name
        # self.all_modules = config["model"]["name"]
        self.need_subchar = config.need_subchar
        self.need_subcomp = config.need_subcomp

        self.backbone = Backbone(config.backbone)
        self.config = config

        if "damagedOrNot" in self.all_modules:
            self.has_damagedOrNot = True
            self.damagedOrNot = Linear(config.damagedOrNot)
        else:
            self.has_damagedOrNot = False

        if "biTransfer" in self.all_modules:
            self.has_biTransfer = True
            self.biTransfer = Linear(config.biTransfer)
        else:
            self.has_biTransfer = False

        self.gnn = GnnModel(config.gnn)

        self.imputation = MLPNet(config)
        print(self.imputation)

        self.student_model = Student_MLP(
            input_dim=405,
            hidden_dims=[512,256],
            output_dim=256,
            activation=nn.ReLU,
            dropout=0.5
        )
        print(self.student_model)

    def forward(self, img, xs, edges_idx, edge_attr, words, component_in_word, word_has_component, character_code):
        # imgs, (self.x, x_add), (self.edge_index, idx_add), self.edge_attr, words

        # backbone
        feat = self.backbone(img)

        # is_damaged
        if self.has_damagedOrNot:
            isDamaged, _ = self.damagedOrNot(feat)

        # biTransfer
        if self.has_biTransfer:
            hde_pred, feat_recover = self.biTransfer(feat)

        if self.has_damagedOrNot:
            isDamagedSoftmax = F.softmax(isDamaged, dim=1)
            isDamagedSoftMax = torch.argmax(isDamagedSoftmax, dim=1)

            bigraph, label_idx, label_attr, label, label_candidate_code, label_candidate_word = search_strategy(
                component_in_word,
                word_has_component, character_code,
                xs, edges_idx, edge_attr,
                hde_pred if self.has_biTransfer else feat,
                words, isDamagedSoftMax, self.need_subchar, self.need_subcomp)
        else:
            bigraph, label_idx, label_attr, label, label_candidate_code, label_candidate_word = search_strategy(
                component_in_word,
                word_has_component, character_code,
                xs, edges_idx, edge_attr,
                hde_pred if self.has_biTransfer else feat,
                words, None, self.need_subchar, self.need_subcomp)

        # x作为MLP的输入  x_embed来监督MLP的输出
        x, edges_attr, edges_index = bigraph.x, bigraph.edge_attr, bigraph.edge_index
        #生成文件X查看输入特征向量
        np.savetxt("x",x.numpy(),fmt="%.4f")
        mlp_output = self.student_model(x.to(img.device))

        # train
        # 三层教师GNN的更新特征向量
        x_embed = self.gnn(x.to(img.device), edges_attr.to(img.device), edges_index.to(img.device),
                            model_type=["EGSAGE", "EGSAGE", "EGSAGE"])

        # 俩层GNN的更新特征向量 用于传递知识给学生模型
        x_embed1 = self.gnn(x.to(img.device), edges_attr.to(img.device), edges_index.to(img.device),
                            model_type=["EGSAGE"])
        x_embed2 = self.gnn(x.to(img.device), edges_attr.to(img.device), edges_index.to(img.device),
                            model_type=["EGSAGE", "EGSAGE"])
        x_embed3 = self.gnn(x.to(img.device), edges_attr.to(img.device), edges_index.to(img.device),
                            model_type=["EGSAGE", "EGSAGE", "EGSAGE"])

        #三层GNN的更新特征向量送入边预测模块
        X = self.imputation([x_embed[label_idx[0]], x_embed[label_idx[1]]])
        #
        X_gnn_imputation = self.imputation([x_embed[label_idx[0]], x_embed[label_idx[1]]])
        # MLP更新的节点特征进行边预测
        X_mlp_imputation = self.imputation([mlp_output[label_idx[0]], mlp_output[label_idx[1]]])

        return isDamaged if self.has_damagedOrNot else None, hde_pred if self.has_biTransfer else None, \
               (feat_recover, feat) if self.has_biTransfer else None, (
               X, label_attr), label_idx, label, label_candidate_word, label_candidate_code, \
               mlp_output, x_embed, X_mlp_imputation, x_embed2, X_gnn_imputation,x_embed1,x_embed3

        # # test
        # X = self.imputation([mlp_output[label_idx[0]], mlp_output[label_idx[1]]])
        # return isDamaged if self.has_damagedOrNot else None, hde_pred if self.has_biTransfer else None, \
        #        (feat_recover, feat) if self.has_biTransfer else None, (
        #            X, label_attr), label_idx, label, label_candidate_word, label_candidate_code, mlp_output


def search_strategy(component_in_word, word_has_component, character_code, xs, edges_idx, edges_attr, feat, words,
                    is_damaged, need_subchar, need_subcomp):
    # 搜索策略确定待识别字符子集, 待处理部件子集, 处理完成的图数据
    # (self.x, x_add), (self.edge_index, idx_add), self.edge_attr
    cur_idx = xs[0].shape[0]
    refer_idx_list, refer_idx, infer_idx, add_idx_start, add_idx_end, add_attr = edges_idx[1], {}, {}, [], [], []
    for idx, r_idx in enumerate(refer_idx_list):
        add_idx_start.extend([cur_idx] * len(r_idx))
        add_idx_end.extend(r_idx)
        refer_idx[cur_idx] = r_idx
        # test = feat[idx, [r_idx]].detach().cpu().numpy().flatten().tolist()
        add_attr.extend(feat[idx, [r_idx]].detach().cpu().numpy().flatten().tolist())
        cur_idx += 1

    # Graph
    x = torch.cat(xs, dim=0)

    add_idx_start, add_idx_end = torch.LongTensor(add_idx_start), torch.LongTensor(add_idx_end)
    add_idx = torch.cat([add_idx_start, add_idx_end, add_idx_end, add_idx_start], dim=0).reshape(2, -1)
    edge_idx = torch.cat([edges_idx[0], add_idx], dim=1)

    add_attr = torch.unsqueeze(torch.FloatTensor(add_attr), dim=1)
    edge_attr = torch.cat([edges_attr, add_attr, add_attr], dim=0)

    bigraph = Data(x=x, edge_index=edge_idx, edge_attr=edge_attr)

    refer_idx_key = sorted(refer_idx.keys())

    for idx, (w, r_idx) in enumerate(zip(words, refer_idx_key)):
        cur_know = refer_idx[r_idx]
        cur_sub_word, cur_sub_component = None, set()
        if need_subchar:
            for k in cur_know:
                if cur_sub_word:
                    cur_sub_word = cur_sub_word.intersection(set(component_in_word[k]))
                else:
                    cur_sub_word = set(component_in_word[k])
            cur_sub_word = list(cur_sub_word)
        else:
            cur_sub_word = list(word_has_component.keys())
        if need_subcomp and is_damaged is not None and is_damaged[idx]:
            for c_w in cur_sub_word:
                cur_sub_component = cur_sub_component.union(set(word_has_component[c_w]))
        else:
            cur_sub_component = cur_sub_component.union(set(cur_know))
        infer_idx[r_idx] = [w, cur_sub_word, list(cur_sub_component)]

    start, end, attr, label, label_candidate_word, label_candidate_code = [], [], [], [], [], []
    for r_idx in refer_idx_key:
        cur_word, cur_candidate_word, cur_end = infer_idx[r_idx]
        start.extend([r_idx] * len(cur_end))
        end.extend(cur_end)
        code = np.array(character_code[cur_word])
        attr.extend(code[cur_end].tolist())
        label.append(cur_candidate_word.index(cur_word))
        cur_candidate_code = []
        for cand_word in cur_candidate_word:
            cur_candidate_code.append(character_code[cand_word])
        cur_candidate_code = torch.FloatTensor(cur_candidate_code)
        label_candidate_code.append(cur_candidate_code)
        label_candidate_word.append(cur_candidate_word)

    label_idx = torch.LongTensor([start, end])
    label_attr = torch.unsqueeze(torch.FloatTensor(attr), dim=1)

    return bigraph, label_idx, label_attr, label, label_candidate_code, label_candidate_word


# 定义学生 MLP 模型
class Student_MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim, activation=nn.ReLU, dropout=0.0):
        super(Student_MLP, self).__init__()
        layers = []
        current_dim = input_dim

        # 动态构建隐藏层
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(activation())  # 添加激活函数
            if dropout > 0.0:  # 如果设置了 Dropout
                layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim

        # 添加输出层
        layers.append(nn.Linear(current_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)
