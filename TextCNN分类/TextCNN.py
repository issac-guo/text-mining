import glob
from collections import Counter
import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
import torch.nn as nn
from pathlib import Path
import jieba

file_path = glob.glob("Sogo_Tfidf/*.txt")
corpus = [open(file).read() for file in file_path]
#输出列表文档前5个词
docs = [doc.split() for doc in corpus]
vocabulary = set([word for doc in docs for word in doc])

data_dir = Path("/root/autodl-tmp/TextCNN/Sogo_Tfidf") 

files = sorted(data_dir.glob("*.txt"))
# assert len(files) == 10
texts = [f.read_text(encoding="utf-8").strip() for f in files]

d = {"C000008":"Finance","C000010":"IT","C000013":"Health",
     "C000014":"Sports","C000016":"Travel","C000020":"Education",
     "C000022":"Recruit","C000023":"Culture","C000024":"Military",
    }

import os
label = []
for dir in os.listdir("Sogo_Tfidf"):
    for key, value in d.items():
        if key in dir:
            label.append(d[key])

dict = {"Finance":0,"IT":1,"Health":2,
        "Sports":3,"Travel":4,"Education":5,
        "Recruit":6,"Culture":7,"Military":8,
        }

labels = []
for l in label:
    labels.append(dict[l])

labels = torch.tensor(labels)

def tokenize(s): 
    return jieba.lcut(s)

tokenized = [tokenize(t) for t in texts]
#终止符，起始符
PAD, UNK = "<pad>", "<unk>"
#统计词频
cnt = Counter(tok for doc in tokenized for tok in doc)
min_freq = 1  # 可调
#构建词表
itos = [PAD, UNK] + [w for w, c in cnt.items() if c >= min_freq]
#给每个词分配索引
stoi = {w:i for i, w in enumerate(itos)}
PAD_IDX, UNK_IDX = stoi[PAD], stoi[UNK]
vocab_size = len(itos)

def encode(doc): 
    #get函数来找tok的索引，找不到就返回UNK_IDX(词频过低未纳入词典)
    return torch.tensor([stoi.get(tok, UNK_IDX) for tok in doc], dtype=torch.long)
encoded = [encode(doc) for doc in tokenized]  # list[tensor(L_i)]

data = list(zip(encoded, labels))

def collate_fn(batch):
    #zip* 代表解压 
    #xs是一个5元的元组
    xs, ys = zip(*batch)  # xs: list[tensor(L_i)]
    #batch_first=True 代表横着拼接
    x_pad = pad_sequence(xs, batch_first=True, padding_value=PAD_IDX)  # [B, max_len]
    y = torch.tensor(ys, dtype=torch.long)
    return x_pad, y

loader = DataLoader(data, batch_size=2, shuffle=True, collate_fn=collate_fn)

x, y = next(iter(loader))
print("x:", x.shape, "y:", y.shape)  # 例如: torch.Size([5, 37]) torch.Size([5])
print("vocab_size:", vocab_size, "PAD_IDX:", PAD_IDX, "UNK_IDX:", UNK_IDX)

import torch
import torch.nn as nn
import torch.nn.functional as F

class TextCNN(nn.Module):
    # fc_hidden_size 代表隐藏单元个数，num_classes 代表分类数
    def __init__(self, vocab_size=259490, embedding_size=256, window_size=None, 
                 out_channels=2, fc_hidden_size=128, num_classes=9, padding_idx=None):
        super().__init__()                            
        if window_size is None:
            window_size = [3, 4, 5]
        self.vocab_size = vocab_size
        self.embedding_size = embedding_size
        self.window_size = window_size
        self.out_channels = out_channels
        self.fc_hidden_size = fc_hidden_size
        self.num_classes = num_classes

        self.token_embedding = nn.Embedding(
            self.vocab_size, self.embedding_size, padding_idx=padding_idx
        )

        # ✅ 用 ModuleList 注册子模块；Conv2d 的 kernel=(k, embedding_size)
        self.convs = nn.ModuleList([
            nn.Conv2d(1, out_channels, kernel_size=(k, embedding_size))
            for k in window_size
        ])
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(len(self.window_size) * self.out_channels, self.num_classes)

    def forward(self, x, labels=None):                # x: [B, L] (Long)
        x = self.token_embedding(x)                   # [B, L, E]
        x = x.unsqueeze(1)                            # [B, 1, L, E]
        feats = []
        for conv in self.convs:
            h = F.relu(conv(x))                       # [B, C, L-k+1, 1]
            h = self.max_pool(h).squeeze(-1).squeeze(-1)  # [B, C]
            feats.append(h)
        feats = torch.cat(feats, dim=1)               # [B, C * len(k)]
        feats = self.dropout(feats)
        logits = self.classifier(feats)               # [B, num_classes]
        if labels is not None:
            loss = F.cross_entropy(logits, labels)
            # print(logits, labels)
            return loss, logits
        return logits

model = TextCNN()
loss, logits = model(x, y)

from torch.utils.data import random_split
from torch.nn.utils import clip_grad_norm_

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

#数据集，验证集分割
full_dataset = data
val_ratio = 0.1
val_size = int(len(full_dataset) * val_ratio)
train_size = len(full_dataset) - val_size
train_data, val_data = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_data, batch_size=10, shuffle=True, collate_fn=collate_fn)
val_loader   = DataLoader(val_data,   batch_size=10, shuffle=False, collate_fn=collate_fn)

num_classes = int(torch.tensor(labels).max().item() + 1)

model = TextCNN(
    vocab_size=vocab_size,
    embedding_size=256,
    window_size=[3,4,5],
    out_channels=128,              
    fc_hidden_size=128,            
    num_classes=num_classes,
    padding_idx=PAD_IDX            
).to(device)

#优化器
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
#mode = "min" 代表我们要最小化的指标是验证集的损失  factor=0.5每次减少一半 patience=1代表如果连续1个epoch没有提升就减少学习率
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)

def evaluate(model, loader):
    model.eval()
    total, correct, total_loss = 0, 0, 0.0
    #在评估时不需要计算梯度
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            loss, logits = model(x, labels=y)
            #loss.item()代表一个batch的loss  y.size(0)代表这个batch的样本数 .item()把张量转换为数值
            total_loss += loss.item() * y.size(0)
            #pred代表预测的类别
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            #.size(0)代表batch的样本数
            total += y.size(0)
    return total_loss / total, correct / total

# best_val_loss = float("inf")    #初始化为无穷大
# epochs = 20

# for epoch in range(1, epochs+1):
#     model.train()
#     #running_loss代表累计的损失
#     running_loss = 0.0
#     for i,(x, y) in enumerate(train_loader):
#         print("number:",i)
#         x = x.to(device)
#         y = y.to(device)
#         optimizer.zero_grad()
#         loss, logits = model(x, labels=y)
#         if not loss.isnan():
#             print(loss)
#             #优化器梯度清零
#             # optimizer.zero_grad()
#             #反向传播
#             loss.backward()
#             #防止梯度爆炸
#             clip_grad_norm_(model.parameters(), max_norm=5.0)   
#             #迭代
#             optimizer.step()

#             running_loss += loss.item() * y.size(0)
#         else:
#             print("Loss is NaN, skipping this batch.")
#     #平均损失
#     train_loss = running_loss / len(train_loader.dataset)
#     val_loss, val_acc = evaluate(model, val_loader)
#     #scheduler.step代表根据验证集的损失调整学习率
#     scheduler.step(val_loss)

#     print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")

#     if val_loss < best_val_loss:
#         best_val_loss = val_loss
#         torch.save({
#             "model_state": model.state_dict(),
#             "vocab_size": vocab_size,
#             "pad_idx": PAD_IDX,
#             "num_classes": num_classes,
#         }, "textcnn_best.pt")
#         print("Saved best model to textcnn_best.pt")


ckpt = torch.load("textcnn_best.pt", map_location=device)
model.load_state_dict(ckpt["model_state"])

#模型评估模式，不训练
model.eval()

def predict_one(raw_text: str):
    toks = tokenize(raw_text)
    ids = encode(toks)                  
    x = ids.unsqueeze(0)                
    with torch.no_grad():
        logits = model(x.to(device))    
        pred = logits.argmax(dim=1).item()
        prob = torch.softmax(logits, dim=1)[0, pred].item()
    return pred, prob

for i in range(len(corpus)):
    try:
        pred, prob = predict_one(corpus[i])
    except Exception as e:
        print(e)
        print(f"Error processing text: {i}")
        continue
    print(f"pred={pred}, prob={prob:.4f}")