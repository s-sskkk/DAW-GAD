"""Original graph preprocessing and encoder reference arithmetic."""
import random
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F


def set_seed(seed):
    # 流程：固定随机种子和计算后端设置，保证重复实验结果可复现。
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True



def Affinity_Gated_Residual_Encoder(feat_):
    # 流程：计算各跳表示与原始属性的亲和权重，残差融合后得到多跳节点表示。
    """Fuse propagated states with an affinity-gated residual connection."""
    device = feat_[0].device
    base_fea = feat_[0].to(device)
    norm_base_fea = torch.norm(base_fea, 2, 1).add(1e-10)

    attention_score_list = []

    # DAW-GAD 核心②：按节点估计各传播尺度与原始属性的亲和度，抑制过度平滑。
    for i in range(1, len(feat_)):
        fea = feat_[i].to(device)
        norm_fea = torch.norm(fea, 2, 1).add(1e-10)
        temp = (fea * base_fea).sum(1) / (norm_fea * norm_base_fea)
        attention_score_list.append(temp.unsqueeze(1))

    attention_scores = torch.cat(attention_score_list, dim=1)
    attention_weights = F.softmax(attention_scores, dim=1)

    for i in range(1, len(feat_)):
        fea = feat_[i].to(device)

        temp = attention_weights[:, i - 1].unsqueeze(1)
        feat_[i] = (1-temp) * fea + temp * base_fea

    embedding_fea = sum(feat_[1:]) / (len(feat_) - 1)

    return embedding_fea



def preprocess_features(features):
    # 流程：按行归一化节点属性，消除不同节点特征尺度的影响。
    rowsum = np.array(features.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    features = r_mat_inv.dot(features)
    return features



def normalize_adj(adj):
    # 流程：按节点度对邻接矩阵进行对称归一化。
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt)



def process_adj(adj):
    # 流程：对图进行无向化、归一化并转换为稀疏张量。
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    adj = normalize_adj(adj)
    adj = sparse_mx_to_torch_sparse_tensor(adj)
    return adj



def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    # 流程：将 SciPy 稀疏矩阵转换为 PyTorch 稀疏张量。
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse_coo_tensor(indices, values, shape)

