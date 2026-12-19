#!/usr/bin/env python3
# -*- coding:utf-8 -*-
import math
import time
import pandas as pd
import torch
from torch import nn
from d2l import torch as d2l
from torchkeras import summary
from torch.utils.data import DataLoader, Dataset
from torch.utils.data import Dataset, DataLoader, random_split, Subset
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import numpy as np
import random
from torchsummary import summary
torch.set_printoptions(edgeitems=1000)

def sequence_mask(X, valid_len, value=0):
    """在序列中屏蔽不相关的项

    Defined in :numref:`sec_seq2seq_decoder`"""
    maxlen = X.size(1)
    mask = torch.arange((maxlen), dtype=torch.float32,
                        device=X.device)[None, :] < valid_len[:, None]
    #print(f"mask.shape:{mask.shape}")
    X[~mask] = value
    return X
def masked_softmax(X, valid_lens):
    """通过在最后一个轴上掩蔽元素来执行softmax操作

    Defined in :numref:`sec_attention-scoring-functions`"""
    # X:3D张量，valid_lens:1D或2D张量
    if valid_lens is None:
        return nn.functional.softmax(X, dim=-1)
    else:
        shape = X.shape
        if valid_lens.dim() == 1:
            valid_lens = torch.repeat_interleave(valid_lens, shape[1])
        else:
            valid_lens = valid_lens.reshape(-1)
        # 最后一轴上被掩蔽的元素使用一个非常大的负值替换，从而其softmax输出为0
        X = sequence_mask(X.reshape(-1, shape[-1]), valid_lens,
                              value=-1e6)
        return nn.functional.softmax(X.reshape(shape), dim=-1)

def transpose_qkv(X, num_heads):
    """为了多注意力头的并行计算而变换形状"""
    # 输入X的形状：(batch_size,查询或者“键－值”对的个数,num_hiddens)
    # 输出X的形状：(batch_size,查询或者“键－值”对的个数,num_heads,num_hiddens/num_heads)
    X = X.reshape(X.shape[0], X.shape[1], num_heads, -1)
    # 输出X的形状：(batch_size,num_heads,查询或者“键－值”对的个数,
    # num_hiddens/num_heads)
    X = X.permute(0, 2, 1, 3)
    # 最终输出的形状：(batch_size*num_heads,查询或者“键－值”对的个数,
    # num_hiddens/num_heads)
    return X.reshape(-1, X.shape[2], X.shape[3])

def transpose_output(X, num_heads):
    """逆转transpose_qkv函数的操作"""
    X = X.reshape(-1, num_heads, X.shape[1], X.shape[2])#(batch_size, num_heads, seq_len, depth)
    X = X.permute(0, 2, 1, 3)#(batch_size, seq_len, num_heads, depth)。
    return X.reshape(X.shape[0], X.shape[1], -1)#(batch_size, seq_len, num_heads * depth)。
def set_random_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    np.random.seed(seed)  # Numpy module.
    random.seed(seed)  # Python random module.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
#基于位置的前馈网络
#@save
class PositionWiseFFN(nn.Module):
    """基于位置的前馈网络"""
    def __init__(self, ffn_num_input, ffn_num_hiddens, ffn_num_outputs,
                 **kwargs):
        super(PositionWiseFFN, self).__init__(**kwargs)
        self.dense1 = nn.Linear(ffn_num_input, ffn_num_hiddens)
        self.relu = nn.ReLU()
        self.dense2 = nn.Linear(ffn_num_hiddens, ffn_num_outputs)

    def forward(self, X):
        return self.dense2(self.relu(self.dense1(X)))


#残差连接和层规范化
#@save
class AddNorm(nn.Module):
    """残差连接后进行层规范化"""
    def __init__(self, normalized_shape, dropout, **kwargs):
        super(AddNorm, self).__init__(**kwargs)
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(normalized_shape)

    def forward(self, X, Y):
        #print("Addnorm-out:",self.ln(self.dropout(Y) + X))
        return self.ln(self.dropout(Y) + X)

class DotProductAttention(nn.Module):
    """缩放点积注意力"""
    def __init__(self, dropout, **kwargs):
        super(DotProductAttention, self).__init__(**kwargs)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
    def forward(self, queries, keys, values, valid_lens=None):
        d = queries.shape[-1]
        scores = torch.bmm(queries, keys.transpose(1,2)) / math.sqrt(d)
        #print("scores-shape:", scores.shape)
        #print("scores:",scores)
        #self.attention_weights = masked_softmax(scores, valid_lens)
        self.attention_weights = self.relu(scores)
        #print("attention_weights:",self.attention_weights)
        #print("DotProductAttention-output:", torch.bmm(self.dropout(self.attention_weights), values))
        return torch.bmm(self.dropout(self.attention_weights), values)

class MultiHeadAttention(nn.Module):
    """多头注意力"""
    def __init__(self, key_size, query_size, value_size, num_hiddens,
                 num_heads, dropout, bias=False, **kwargs):
        super(MultiHeadAttention, self).__init__(**kwargs)
        self.num_heads = num_heads
        self.attention = DotProductAttention(dropout)
        self.W_q = nn.Linear(query_size, num_hiddens, bias=bias)
        self.W_k = nn.Linear(key_size, num_hiddens, bias=bias)
        self.W_v = nn.Linear(value_size, num_hiddens, bias=bias)
        self.W_o = nn.Linear(num_hiddens, num_hiddens, bias=bias)

    def forward(self, queries, keys, values, valid_lens):
        # print("Wq-shape:", self.W_q(queries).shape)
        #print(f"querie-output:\n {self.W_q(queries)}")
        # print("WK-shape:", self.W_k(keys).shape)
        # print(f"keys-output:\n {self.W_k(keys)}")
        # print("WV-shape:", self.W_v(values).shape)
        # print(f"value-output:\n {self.W_v(values)}")
        queries = transpose_qkv(self.W_q(queries), self.num_heads)
        keys = transpose_qkv(self.W_k(keys), self.num_heads)
        values = transpose_qkv(self.W_v(values), self.num_heads)
        # print(f"queriet:\n {queries.shape}")

        if valid_lens is not None:
            valid_lens = torch.repeat_interleave(valid_lens, repeats=self.num_heads, dim=0)

        output = self.attention(queries, keys, values, valid_lens)
        self.attention_weights = self.attention.attention_weights  # 添加这一行 将注意力权重保存到 MultiHeadAttention 实例中，以便在需要时可以访问这些权重。
        output_concat = transpose_output(output, self.num_heads)
        #print(f"multi-head attention-output:\n {self.W_o(output_concat)}")
        return self.W_o(output_concat)
#编码器，Transformer编码器中的任何层都不会改变其输入的形状
class EncoderBlock(nn.Module):
    """Transformer编码器块"""
    def __init__(self, key_size, query_size, value_size, num_hiddens,
                 norm_shape, ffn_num_input, ffn_num_hiddens, num_heads,
                 dropout, use_bias=False):
        super(EncoderBlock, self).__init__()
        #self.attention = MultiHeadAttention(num_hiddens, num_heads, dropout, use_bias)
        self.attention = MultiHeadAttention(key_size, query_size, value_size, num_hiddens, num_heads, dropout, use_bias)
        self.addnorm1 = AddNorm(norm_shape, dropout)
        self.ffn = PositionWiseFFN(ffn_num_input, ffn_num_hiddens, num_hiddens)
        self.addnorm2 = AddNorm(norm_shape, dropout)

    def forward(self, X, valid_lens):
        Y = self.addnorm1(X, self.attention(X, X, X, valid_lens))
        return self.addnorm2(Y, self.ffn(Y))

class TransformerEncoder(nn.Module):
    """Transformer编码器"""
    def __init__(self, input_dim, key_size, query_size, value_size,
                 num_hiddens, norm_shape, ffn_num_input, ffn_num_hiddens,
                 num_heads, num_layers, dropout, use_bias=False):
        super(TransformerEncoder, self).__init__()
        self.num_hiddens = num_hiddens
        self.input_projection = nn.Linear(input_dim, num_hiddens)
        self.pos_encoding = d2l.PositionalEncoding(num_hiddens, dropout)
        self.blks = nn.Sequential()
        for i in range(num_layers):
            self.blks.add_module("block"+str(i),
                                 EncoderBlock(key_size, query_size, value_size, num_hiddens,
                                              norm_shape, ffn_num_input, ffn_num_hiddens,
                                              num_heads, dropout, use_bias))

    def forward(self, X, valid_lens, *args):
        X = self.input_projection(X)  # 直接投影到隐藏维度,将输入的特征维度转换为num_hiddens，使得后续的计算在相同的隐藏维度空间中进行。
        X = self.pos_encoding(X * math.sqrt(self.num_hiddens))
        #print("位置编码后的输入：",X)
        #print("位置编码后的输入维度:",X.shape)
        #X_np = X.detach().numpy()
        # 逐行保存到txt文件
        # with open('encoded_input_Relu_16QAM.txt', 'w') as f:
        #     for i in range(X_np.shape[0]):
        #         np.savetxt(f, X_np[i])
        self.attention_weights = [None] * len(self.blks)#初始化一个列表,用来存储每个EncoderBlock中注意力权重的信息
        for i, blk in enumerate(self.blks):
            X = blk(X, valid_lens)
            self.attention_weights[i] = blk.attention.attention_weights
        return X
#在前向传播过程中，代码会逐个遍历每个 EncoderBlock，并将每个块内 MultiHeadAttention 层计算得到的注意力权重 blk.attention.attention_weights 存储到 self.attention_weights 中的相应位置。
# 这样做的目的是为了在需要时可以访问和分析每个块中注意力权重的变化和分布，有助于理解模型对输入数据的关注和处理情况。
# 调制信号分类模型

class ModulationClassificationModel(nn.Module):
    def __init__(self, encoder, num_classes):
        super(ModulationClassificationModel, self).__init__()
        self.encoder = encoder
        self.fc = nn.Linear(encoder.num_hiddens, num_classes)

    def forward(self, X, valid_lens):
        enc_outputs = self.encoder(X, valid_lens)
        print(f"encoder-output-shape: {enc_outputs.shape}")
        #print(f"enc_outputs:\n {enc_outputs}")
        output = enc_outputs.mean(dim=1)#通过平均池化（或其他聚合方法）得到一个固定长度的表示
        #print(f"output-mean:\n {output}")
        #print(f"output-shape:\n {output.shape}")
        #print(f"分类output-shape:\n {self.fc(output).shape}")
        #对编码器输出的所有时间步求平均，得到一个固定长度的向量.这是你的分类标记或序列表示。
        return self.fc(output)


def calculate_valid_lens(X):
    # 这个函数应返回一个张量，包含每个序列的实际有效长度
    # 假设X是(batch_size, seq_len, feature_dim)
    valid_lens = []
    for x in X:
        valid_len = len(x)  # 根据实际数据计算有效长度
        valid_lens.append(valid_len)
    return torch.tensor(valid_lens)

class WrappedModel(nn.Module):
    def __init__(self, model):
        super(WrappedModel, self).__init__()
        self.model = model

    def forward(self, X):
        valid_lens = torch.tensor([X.size(1)] * X.size(0), device=X.device)
        return self.model(X, valid_lens)

if __name__ == '__main__':
    np.set_printoptions(threshold=np.inf, linewidth=np.inf, precision=18, suppress=True)

    # 创建 TransformerEncoder 实例
    encoder = TransformerEncoder(input_dim=2, key_size=32, query_size=32, value_size=32,
                                 num_hiddens=32, norm_shape=32, ffn_num_input=32, ffn_num_hiddens=64,
                                 num_heads=4, num_layers=1, dropout=0)

    # 创建 ModulationClassificationModel 实例
    model = ModulationClassificationModel(encoder, num_classes=4)
    # 加载之前训练保存的模型权重
    model.load_state_dict(torch.load('F:/bishe_transformer/code/Transoformer-test/layers/model/仅模型参数-relu/1层-Relu-modulation_classification4分类_model-10dB-4ASK-无valid_lens.pth', map_location=torch.device('cpu')))
    # model.load_state_dict(torch.load(
    #     'F:/bishe_transformer/code/Transoformer-test/layers/model/仅模型参数/1层-modulation_classification4分类_model-10dB-4ASK-无valid_lens.pth',
    #     map_location=torch.device('cpu')))
    #model.load_state_dict(torch.load('quantized_model.pth',map_location=torch.device('cpu')))

    model.eval()  # 设置模型为评估模式，确保不启用 dropout 等训练时使用的技术
    # 准备输入数据，这里假设你有一个名为 X 的输入数据和名为 valid_lens 的有效长度
    # 注意：数据应该和训练时的数据格式一致，如果有预处理要进行相同的预处理
    # 读取文本文件中的数据
    #file_path = 'F:/bishe_transformer/生成星座图/IQ生成/IO_10dB-4ask-8psk/IO_10dB_test/4ASK/IQ_4ASK_10dB_1.txt'  # 替换为你的文本文件路径
    #file_path = 'F:/bishe_transformer/生成星座图/IQ生成/IO_10dB-4ask-8psk/IO_10dB_test/8PSK/IQ_8PSK_10dB_1.txt'  # 替换为你的文本文件路径
    file_path = 'F:/bishe_transformer/生成星座图/IQ生成/IO_10dB-4ask-8psk/IO_10dB_test/16QAM/IQ_16QAM_10dB_1.txt'  # 替换为你的文本文件路径

    with open(file_path, 'r') as file:
        lines = file.readlines()

    # 解析数据
    data = []
    for line in lines:
        real, imag = line.split()  # 假设文本文件中实部和虚部用空格分隔
        data.append([float(real), float(imag)])

    # 转换为Tensor
    iq_tensor = torch.tensor(data, dtype=torch.float32)

    # 假设模型要求添加批次维度（batch_size, seq_len, features）
    iq_tensor = iq_tensor.unsqueeze(0)  # 在第一维度上添加批次维度

    # 打印加载的数据形状
    print("Loaded IQ data shape:", iq_tensor.shape)

    valid_lens = torch.tensor([iq_tensor.shape[1]])  # 示例有效长度，可以根据具体情况设定
    #print("valid_lens:",valid_lens)
    # 进行推理
    t0 = time.time()
    with torch.no_grad():
        outputs = model(iq_tensor, valid_lens=None)
        print("model output(softmax之前输出的特征向量)：",outputs)
        predicted_class = torch.argmax(outputs, dim=1).item()

    # 打印预测结果
    print("Predicted class:", predicted_class)
    print("recognize the result：16QAM")
    t1 = time.time()
    print('耗时%0.3f秒钟' % (t1 - t0))
    #print("W_q weight:\n", model.encoder.blks.block0.attention.W_k.weight.data)