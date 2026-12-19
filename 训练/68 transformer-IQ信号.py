import math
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
        self.Gelu = nn.GELU()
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
        return self.ln(self.dropout(Y) + X)

"""  GPT4o实现
class MultiHeadAttention(nn.Module):
    def __init__(self, num_hiddens, num_heads, dropout, bias=False):
        super(MultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        self.num_hiddens = num_hiddens
        self.dropout = nn.Dropout(dropout)

        assert num_hiddens % num_heads == 0, "num_hiddens should be divisible by num_heads"
        self.depth = num_hiddens // num_heads

        self.W_q = nn.Linear(num_hiddens, num_hiddens, bias=bias)
        self.W_k = nn.Linear(num_hiddens, num_hiddens, bias=bias)
        self.W_v = nn.Linear(num_hiddens, num_hiddens, bias=bias)
        self.W_o = nn.Linear(num_hiddens, num_hiddens, bias=bias)

    def forward(self, queries, keys, values, valid_lens):
        # queries, keys, values: (batch_size, num_queries/num_kv, num_hiddens)
        # valid_lens: None or (batch_size,) or (batch_size, num_queries)

        batch_size = queries.shape[0]

        queries = self.W_q(queries).reshape(batch_size, -1, self.num_heads, self.depth).transpose(1, 2)
        keys = self.W_k(keys).reshape(batch_size, -1, self.num_heads, self.depth).transpose(1, 2)
        values = self.W_v(values).reshape(batch_size, -1, self.num_heads, self.depth).transpose(1, 2)

        if valid_lens is not None:
            valid_lens = valid_lens.repeat_interleave(self.num_heads, dim=0)

        output, self.attention_weights = self.scaled_dot_product_attention(queries, keys, values, valid_lens)
        output = output.transpose(1, 2).reshape(batch_size, -1, self.num_hiddens)
        return self.W_o(output)

    def scaled_dot_product_attention(self, queries, keys, values, valid_lens=None):
        d_k = queries.shape[-1]
        scores = torch.matmul(queries, keys.transpose(-2, -1)) / math.sqrt(d_k)
        # 如果提供了valid_lens, 使用它来屏蔽不合法的注意力权重
        if valid_lens is not None:
            shape = scores.shape
            scores = scores.reshape(-1, shape[-1])
            for i, valid_len in enumerate(valid_lens):
                scores[i, valid_len:] = float('-inf')
            scores = scores.reshape(shape)

        attention_weights = nn.functional.softmax(scores, dim=-1)
        output = torch.matmul(self.dropout(attention_weights), values)
        return output, attention_weights
"""
class DotProductAttention(nn.Module):
    """缩放点积注意力"""
    def __init__(self, dropout, **kwargs):
        super(DotProductAttention, self).__init__(**kwargs)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
    def forward(self, queries, keys, values, valid_lens=None):
        d = queries.shape[-1]
        scores = torch.bmm(queries, keys.transpose(1,2)) / math.sqrt(d)
        self.attention_weights = masked_softmax(scores, valid_lens)
        #self.attention_weights=self.relu(scores)
        return torch.bmm(self.dropout(self.attention_weights), values)


class MultiHeadAttention(nn.Module):
    """多头注意力"""
    def __init__(self, key_size, query_size, value_size, num_hiddens,
                 num_heads, dropout,normalized_shape, bias=False, **kwargs):
        super(MultiHeadAttention, self).__init__(**kwargs)
        self.num_heads = num_heads
        self.attention = DotProductAttention(dropout)
        self.W_q = nn.Linear(query_size, num_hiddens, bias=bias)
        self.W_k = nn.Linear(key_size, num_hiddens, bias=bias)
        self.W_v = nn.Linear(value_size, num_hiddens, bias=bias)
        self.W_o = nn.Linear(num_hiddens, num_hiddens, bias=bias)

    def forward(self, queries, keys, values, valid_lens):
        queries = transpose_qkv(self.W_q(queries), self.num_heads)
        keys = transpose_qkv(self.W_k(keys), self.num_heads)
        values = transpose_qkv(self.W_v(values), self.num_heads)

        if valid_lens is not None:
            valid_lens = torch.repeat_interleave(valid_lens, repeats=self.num_heads, dim=0)

        output = self.attention(queries, keys, values, valid_lens)

        self.attention_weights = self.attention.attention_weights  # 添加这一行 将注意力权重保存到 MultiHeadAttention 实例中，以便在需要时可以访问这些权重。
        output_concat = transpose_output(output, self.num_heads)
        return self.W_o(output_concat)
#编码器，Transformer编码器中的任何层都不会改变其输入的形状
class EncoderBlock(nn.Module):
    """Transformer编码器块"""
    def __init__(self, key_size, query_size, value_size, num_hiddens,
                 norm_shape, ffn_num_input, ffn_num_hiddens, num_heads,
                 dropout, use_bias=False,):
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
                                              num_heads, dropout,use_bias))

    def forward(self, X, valid_lens, *args):
        X = self.input_projection(X)  # 直接投影到隐藏维度,将输入的特征维度转换为num_hiddens，使得后续的计算在相同的隐藏维度空间中进行。
        X = self.pos_encoding(X * math.sqrt(self.num_hiddens))
        #print(f"输入X维度:\n {X.shape}")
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
        #print(f"enc_outputs-shape:\n {enc_outputs.shape}")

        output = enc_outputs.mean(dim=1)
        #print(f"output-shape:\n {output.shape}")
        #print(f"分类output-shape:\n {self.fc(output).shape}")
        #对编码器输出的所有时间步求平均，得到一个固定长度的向量。这是你的分类标记或序列表示。
        return self.fc(output)
    #将这个固定长度的向量通过全连接层，得到分类结果
# 数据加载器（你需要自定义适合你的数据集）
class IQDataset(Dataset):
    def __init__(self, iq_data, labels):
        self.iq_data = iq_data
        self.labels = labels

    def __len__(self):
        return len(self.iq_data)

    def __getitem__(self, idx):
        return self.iq_data[idx], self.labels[idx]


def load_iq_data(iq_data_path, labels_path, batch_size, train_ratio=0.5, val_ratio=0.25, test_ratio=0.125):
    # 读取IQ数据
    iq_data = []
    with open(iq_data_path, 'r') as f:
        for line in f:
            i, q = map(float, line.strip().split())
            iq_data.append([i, q])

    # 将IQ数据转换为张量，并将每128行分成一个样本
    iq_data = torch.tensor(iq_data)
    num_samples = iq_data.size(0) // 128
    iq_data = iq_data.view(num_samples, 128, 2)#(400, 128, 2)
    #print(iq_data)
    # print(iq_data.size(0))
    # 读取标签
    labels = []
    with open(labels_path, 'r') as f:
        for line in f:
            labels.append(int(line.strip()))

    labels = torch.tensor(labels)
    # print(labels)
    # print(labels.size(0))
    # 确保数据和标签数量一致
    assert iq_data.size(0) == labels.size(0), "数据样本数与标签数不一致"

    # dataset = IQDataset(iq_data, labels)
    # # 计算各数据集的大小
    # total_size = len(dataset)
    #
    # train_size = int(total_size * train_ratio)
    #
    # val_size = int(total_size * val_ratio)
    #
    # test_size = total_size - train_size - val_size
    #
    # set_random_seed(42)
    # # 划分数据集
    # train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])
    # 将数据按标签分组
    data_by_label = {}
    for idx, label in enumerate(labels):
        if label.item() not in data_by_label:
            data_by_label[label.item()] = []
        data_by_label[label.item()].append(idx)

    train_indices = []
    val_indices = []
    test_indices = []

    # 按类别划分数据集
    for label, indices in data_by_label.items():
        random.seed(42)
        random.shuffle(indices)
        num_samples = len(indices)
        train_end = int(train_ratio * num_samples)
        val_end = train_end + int(val_ratio * num_samples)

        train_indices.extend(indices[:train_end])
        val_indices.extend(indices[train_end:val_end])
        test_indices.extend(indices[val_end:])

    # 创建子集
    train_dataset = Subset(IQDataset(iq_data, labels), train_indices)
    val_dataset = Subset(IQDataset(iq_data, labels), val_indices)
    test_dataset = Subset(IQDataset(iq_data, labels), test_indices)

    # 创建DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader
    #return DataLoader(dataset, batch_size=batch_size, shuffle=True)

#训练模型
# num_hiddens, num_layers, dropout, batch_size, num_steps = 32, 1, 0, 32, 10
# lr, num_epochs, device = 0.005, 20, d2l.try_gpu()
# ffn_num_input, ffn_num_hiddens, num_heads = 32, 64, 4
# key_size, query_size, value_size = 32, 32, 32
# norm_shape = [32]

num_hiddens, num_layers, dropout, batch_size, num_steps = 64, 2, 0, 32, 10
lr, num_epochs, device = 0.005, 20, d2l.try_gpu()
ffn_num_input, ffn_num_hiddens, num_heads = 64, 128, 8
key_size, query_size, value_size = 64, 64, 64
norm_shape = [64]

# 加载数据


# print(len(train_loader))
# print(len(val_loader))
# print(len(test_loader))



#设定分类任务的类别数
num_classes = 4

encoder = TransformerEncoder(
    input_dim=2, key_size=key_size, query_size=query_size, value_size=value_size,
    num_hiddens=num_hiddens, norm_shape=norm_shape, ffn_num_input=ffn_num_input,
    ffn_num_hiddens=ffn_num_hiddens, num_heads=num_heads, num_layers=num_layers,
    dropout=dropout)

model = ModulationClassificationModel(encoder, num_classes)
model.to(device)

# 损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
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

def train_model(model, train_loader, val_loader, num_epochs, lr):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_losses = []
    train_accuracies = []
    val_losses = []
    val_accuracies = []

    for epoch in range(num_epochs):
        model.train()
        total_loss, correct = 0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            #print("X.size(1)", X.size(1))
            #print("X.size(0)", X.size(0))
            #valid_lens = torch.tensor([X.size(1)] * X.size(0), device=device)#有效长度128
            #print("有效长度",valid_lens)
            y_hat = model(X, valid_lens=None)
            # print(f'y_hat 形状: {y_hat.shape}')
            # print(f'y 形状: {y.shape}')
            loss = loss_fn(y_hat, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (y_hat.argmax(dim=1) == y).sum().item()
        train_losses.append(total_loss / len(train_loader))
        train_accuracies.append(correct / len(train_loader.dataset))

        model.eval()
        val_loss, val_correct = 0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                #valid_lens = torch.tensor([X.size(1)] * X.size(0), device=device)
                y_hat = model(X, valid_lens=None)
                val_loss += loss_fn(y_hat, y).item()
                val_correct += (y_hat.argmax(dim=1) == y).sum().item()
        val_losses.append(val_loss / len(val_loader))
        val_accuracies.append(val_correct / len(val_loader.dataset))

        print(
            f'Epoch {epoch + 1}, Train Loss: {train_losses[-1]:.4f}, Train Acc: {train_accuracies[-1]:.4f}, Val Loss: {val_losses[-1]:.4f}, Val Acc: {val_accuracies[-1]:.4f}')
    return train_losses, train_accuracies, val_losses, val_accuracies
def plot_training_curves(train_losses, train_accuracies, val_losses, val_accuracies):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label='Train Loss')
    plt.plot(epochs, val_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Loss Curves')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accuracies, label='Train Accuracy')
    plt.plot(epochs, val_accuracies, label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Accuracy Curves')
    plt.legend()

    plt.show()

def evaluate_model(model, test_loader):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()
    all_preds = []
    all_labels = []
    correct = 0
    total = 0
    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)
            valid_lens = torch.tensor([X.size(1)] * X.size(0), device=device)
            y_hat = model(X, valid_lens)
            preds = y_hat.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            correct += (preds == y).sum().item()
            total += y.size(0)
    accuracy = correct / total
    print(f'Test Accuracy: {accuracy:.4f}')
    return np.array(all_preds), np.array(all_labels)

def plot_confusion_matrix(preds, labels, classes):
    cm = confusion_matrix(labels, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(cmap=plt.cm.Blues)
    plt.title('Confusion matrix')
    plt.tight_layout()  # 自动调整布局以适应标签
    plt.show()

# 设置随机种子
set_random_seed(42)
batch_size = 32
iq_data_path = 'F:/bishe_transformer/生成星座图/IQ生成/IO_8dB_train/total.txt'
labels_path = 'F:/bishe_transformer/生成星座图/IQ生成/IO_8dB_train/label.txt'
#data_loader = load_iq_data(iq_data_path, labels_path, batch_size)
train_loader, val_loader, test_loader = load_iq_data(iq_data_path, labels_path, batch_size)
print("train:",len(train_loader))
print("val:",len(val_loader))
print("test_loader :",len(test_loader ))
# 包装模型以兼容 torchsummary
wrapped_model = WrappedModel(model)
# 打印模型结构
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
wrapped_model.to(device)
summary(wrapped_model, input_size=(128, 2))
#summary(model, input_size=(128, 2))
# # 测试加载的数据
for batch_i, (iq_batch, label_batch) in enumerate(test_loader):
    print(f"Batch {batch_i + 1}")
    print("IQ Data shape:", iq_batch.shape)
    print("Labels shape:", label_batch.shape)
    print("IQ Data:", iq_batch)
    print("Labels:", label_batch)

    #break  # 只打印第一个批次
# 训练模型
train_losses, train_accuracies, val_losses, val_accuracies=train_model(model, train_loader, val_loader, num_epochs=50, lr=0.001)

# 保存训练完的模型
torch.save(model.state_dict(), 'F:/bishe_transformer/code/Transoformer-test/layers/model/仅模型参数-2层编码器-ffn128-8head/'
                               '2层-softmax-modulation_classification4分类_model-8dB-4ASK-无valid_lens.pth')#仅模型参数
#torch.save(model, '1层-softmax-modulation_classification4分类_model-10dB-4ASK-无valid_lens.pth')#整个模型
# 绘制训练过程的曲线
plot_training_curves(train_losses, train_accuracies, val_losses, val_accuracies)

# 评估模型在测试集上的表现
preds, labels = evaluate_model(model, test_loader)

# 绘制混淆矩阵
#plot_confusion_matrix(preds, labels, classes=['4ASK_5dB', '32QAM_5dB', '64QAM_10dB', 'QPSK_5dB'])
#plot_confusion_matrix(preds, labels, classes=['16QAM_13dB', '4ASK_13dB', '8PSK_13dB', 'QPSK_13dB'])
#plot_confusion_matrix(preds, labels, classes=['16QAM_11dB', '4ASK_11dB', '8PSK_11dB', 'QPSK_11dB'])
#plot_confusion_matrix(preds, labels, classes=['16QAM_9dB', '4ASK_9dB', '8PSK_9dB', 'QPSK_9dB'])
plot_confusion_matrix(preds, labels, classes=['16QAM_8dB', '4ASK_8dB', '8PSK_8dB', 'QPSK_8dB'])
#plot_confusion_matrix(preds, labels, classes=['16QAM_7dB', '4ASK_7dB', '8PSK_7dB', 'QPSK_7dB'])
#plot_confusion_matrix(preds, labels, classes=['16QAM_10dB', '4ASK_10dB', '8PSK_10dB', 'QPSK_10dB'])
#plot_confusion_matrix(preds, labels, classes=['16QAM_6dB', '4ASK_6dB', '8PSK_6dB', 'QPSK_6dB'])
#plot_confusion_matrix(preds, labels, classes=['16QAM_5dB', '4ASK_5dB', '8PSK_5dB', 'QPSK_5dB'])
#plot_confusion_matrix(preds, labels, classes=['16QAM_4dB', '4ASK_4dB', '8PSK_4dB', 'QPSK_4dB'])
#plot_confusion_matrix(preds, labels, classes=['16QAM_3dB', '4ASK_3dB', '8PSK_3dB', 'QPSK_3dB'])
#plot_confusion_matrix(preds, labels, classes=['16QAM_2dB', '4ASK_2dB', '8PSK_2dB', 'QPSK_2dB'])
#plot_confusion_matrix(preds, labels, classes=['16QAM_-1dB', '4ASK_-1dB', '8PSK_-1dB', 'QPSK_-1dB'])
#plot_confusion_matrix(preds, labels, classes=['16QAM_-2dB', '4ASK_-2dB', '8PSK_-2dB', 'QPSK_-2dB'])
#plot_confusion_matrix(preds, labels, classes=['16QAM_-4dB', '4ASK_-4dB', '8PSK_-4dB', 'QPSK_-4dB'])
#plot_confusion_matrix(preds, labels, classes=['16QAM_0dB', '4ASK_0dB', '8PSK_0dB', 'QPSK_0dB'])