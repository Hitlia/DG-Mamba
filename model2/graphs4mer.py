import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import MultiheadAttention
from torch_geometric.nn import (
    GINEConv,
    GATv2Conv,
    SAGEConv,
    GCNConv,
    ChebConv,
    TransformerConv,
)
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool
import torch_geometric
import scipy
import math
from model2.graph_learner import *
from model2.mamba_ssm.models.mixer_seq_simple import MixerModel1, MixerModel, MambaModel
# from model2.mamba_ssm.models.mixer_seq_simple import MambaModel
# from model2.s4 import S4Model
from model2.decoders import SequenceDecoder
from model2.astgcn import ASTGCN_block
from model2.s5.s5_model import S5Model
# from model2.liquid_s4 import liquid_S4Model
from functools import partial

def calculate_cosine_decay_weight(max_weight, epoch, epoch_total, min_weight=0):
    """
    Calculate decayed weight (hyperparameter) based on cosine annealing schedule
    Referred to https://arxiv.org/abs/1608.03983
    and https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html
    """
    curr_weight = min_weight + \
        0.5 * (max_weight - min_weight) * (1 + math.cos(epoch / epoch_total  * math.pi))
    return curr_weight

def calculate_normalized_laplacian(adj):
    """
    Args:
        adj: torch tensor, shape (batch, num_nodes, num_nodes)

    L = D^-1/2 (D-A) D^-1/2 = I - D^-1/2 A D^-1/2
    D = diag(A)
    """

    batch, num_nodes, _ = adj.shape
    d = adj.sum(-1)  # (batch, num_nodes)
    d_inv_sqrt = torch.pow(d, -0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    d_mat_inv_sqrt = torch.diag_embed(d_inv_sqrt)  # (batch, num_nodes, num_nodes)

    identity = (torch.eye(num_nodes).unsqueeze(0).repeat(batch, 1, 1)).to(
        adj.device
    )  # (batch, num_nodes, num_nodes)
    normalized_laplacian = identity - torch.matmul(
        torch.matmul(d_mat_inv_sqrt, adj), d_mat_inv_sqrt
    )

    return normalized_laplacian


def feature_smoothing(adj, X):

    # normalized laplacian
    L = calculate_normalized_laplacian(adj)

    feature_dim = X.shape[-1]
    mat = torch.matmul(torch.matmul(X.transpose(1, 2), L), X) / (feature_dim**2)
    loss = mat.diagonal(offset=0, dim1=-1, dim2=-2).sum(-1)  # batched trace
    return loss


def get_knn_graph(x, k, dist_measure="cosine", undirected=True):

    if dist_measure == "euclidean":
        dist = torch.cdist(x, x, p=2.0)
        dist = (dist - dist.min()) / (dist.max() - dist.min())
        knn_val, knn_ind = torch.topk(
            dist, k, dim=-1, largest=False
        )  # smallest distances
    elif dist_measure == "cosine":
        norm = torch.norm(x, dim=-1, p="fro")[:, :, None]
        x_norm = x / norm
        dist = torch.matmul(x_norm, x_norm.transpose(1, 2))
        knn_val, knn_ind = torch.topk(
            dist, k, dim=-1, largest=True
        )  # largest similarities
    else:
        raise NotImplementedError

    adj_mat = (torch.ones_like(dist) * 0).scatter_(-1, knn_ind, knn_val).to(x.device)

    adj_mat = torch.clamp(adj_mat, min=0.0)  # remove negatives

    if undirected:
        adj_mat = (adj_mat + adj_mat.transpose(1, 2)) / 2

    # add self-loop
    I = (
        torch.eye(adj_mat.shape[-1], adj_mat.shape[-1])
        .unsqueeze(0)
        .repeat(adj_mat.shape[0], 1, 1)
        .to(bool)
    ).to(x.device)
    adj_mat = adj_mat * (~I) + I

    # to sparse graph
    edge_index, edge_weight = torch_geometric.utils.dense_to_sparse(adj_mat)

    return edge_index, edge_weight, adj_mat


def prune_adj_mat(adj_mat, num_nodes, method="thresh", edge_top_perc=None, knn=None, thresh=None):
    
    if method == "thresh":
        sorted, indices = torch.sort(
            adj_mat.reshape(-1, num_nodes * num_nodes),
            dim=-1,
            descending=True,
        )
        K = int((num_nodes**2) * edge_top_perc)
        mask = adj_mat > sorted[:, K].unsqueeze(1).unsqueeze(2)
        adj_mat = adj_mat * mask
    elif method == "knn":
        knn_val, knn_ind = torch.topk(
            adj_mat, knn, dim=-1, largest=True
        )
        adj_mat = (torch.ones_like(adj_mat) * 0).scatter_(-1, knn_ind, knn_val).to(adj_mat.device)
    elif method == "thresh_abs":
        mask = (adj_mat > thresh).float()
        adj_mat = adj_mat * mask
    else:
        raise NotImplementedError

    return adj_mat


class GraphS4mer(nn.Module):
    def __init__(
        self,
        input_dim,
        num_nodes,
        dropout,
        num_temporal_layers,
        g_conv,
        num_gnn_layers,
        hidden_dim,
        max_seq_len,
        resolution,
        state_dim=64,
        channels=1,
        temporal_model="liquid_s4",
        bidirectional=False,
        prenorm=False,
        postact=None,
        metric="self_attention",
        adj_embed_dim=10,
        gin_mlp=False,
        train_eps=False,
        prune_method="thresh",
        edge_top_perc=0.5,
        thresh=None,
        temporal_pool="mean",
        graph_pool="sum",
        activation_fn="relu",
        num_classes=1,
        undirected_graph=True,
        use_prior=False,
        K=3,
        regularizations=["feature_smoothing", "degree", "sparse"],
        residual_weight=0.6,
        decay_residual_weight=False,
        **kwargs
    ):
        super().__init__()
        if (resolution is not None) and (max_seq_len % resolution != 0):
            raise ValueError("max_seq_len must be divisible by resolution!")

        self.input_dim = input_dim
        self.num_nodes = num_nodes
        self.edge_top_perc = edge_top_perc
        self.graph_pool = graph_pool
        self.hidden_dim = hidden_dim
        self.state_dim = state_dim
        self.metric = metric
        self.undirected_graph = undirected_graph
        self.use_prior = use_prior
        self.g_conv = g_conv
        self.K = K
        self.regularizations = regularizations
        self.residual_weight = residual_weight
        self.temporal_pool = temporal_pool
        self.temporal_model = temporal_model
        self.max_seq_len = max_seq_len
        self.resolution = resolution
        self.prune_method = prune_method
        self.thresh = thresh
        self.decay_residual_weight = decay_residual_weight

        # temporal layer
        if temporal_model == "gru":
            self.t_model = nn.GRU(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_temporal_layers,
                batch_first=True,
                dropout=dropout,
                bidirectional=bidirectional,
            )
        elif temporal_model == "s4":
            self.t_model = S4Model(
                d_input=input_dim,
                d_model=hidden_dim,
                d_state=state_dim,
                channels=channels,
                n_layers=num_temporal_layers,
                dropout=dropout,
                prenorm=prenorm,
                l_max=max_seq_len,
                bidirectional=bidirectional,
                postact=postact,  # none or 'glu'
                add_decoder=False,
                pool=False,  # hard-coded
                temporal_pool=None,
            )
        elif temporal_model == "simba":
            self.t_model = SiMBA(
                in_chans=input_dim,
                do_cls=False,
                embed_dims=[64, 128, hidden_dim],
                mlp_ratios=[8, 8, 4], 
                depths=[3, 4, 6], 
                sr_ratios=[4, 2, 1], 
                num_stages=3,
            )
        elif temporal_model == "s5":
            self.t_model = S5Model(
                d_input=input_dim,
                d_model=hidden_dim,
                d_state=state_dim,
                channels=channels,
                n_layers=num_temporal_layers,
                dropout=dropout,
                prenorm=prenorm,
            )
        elif temporal_model == "liquid_s4":
            self.t_model = liquid_S4Model(
                d_input=input_dim,
                d_model=hidden_dim,
                d_state=state_dim,
                channels=channels,
                n_layers=num_temporal_layers,
                dropout=dropout,
                prenorm=prenorm,
                l_max=max_seq_len,
                bidirectional=bidirectional,
                postact=postact,  # none or 'glu'
                add_decoder=False,
                pool=False,  # hard-coded
                temporal_pool=None,
                liquid_kernel='kb',
            )
        elif temporal_model == "s6_mamba":
            self.t_model = MambaModel(
                d_input=input_dim,
                d_model=hidden_dim,
                n_layer=num_temporal_layers,
                # rms_norm = True,
                # residual_in_fp32=True,
                # fused_add_norm=True
            )
        elif temporal_model == "s6_block":
            self.t_model = MixerModel1(
                d_input=input_dim,
                d_model=hidden_dim,
                n_layer=num_temporal_layers,
                rms_norm = True,
                residual_in_fp32 = True,
                fused_add_norm = False,
            )
        elif temporal_model == "s6_embedding":
            self.t_model = MixerModel(
                d_input=input_dim,
                d_model=hidden_dim,
                n_layer=num_temporal_layers,
                # rms_norm = True,
                residual_in_fp32 = True,
                # fused_add_norm = True
            )
        elif temporal_model == "no":
            self.t_model = nn.Linear(input_dim, hidden_dim)
        else:
            raise NotImplementedError

        # graph learning layer
        self.attn_layers = GraphLearner(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_nodes=num_nodes,
            embed_dim=adj_embed_dim,
            metric_type=metric,
        )

        # gnn layers
        self.gnn_layers = nn.ModuleList()
        if g_conv == "graphsage":
            for _ in range(num_gnn_layers):
                self.gnn_layers.append(SAGEConv(hidden_dim, hidden_dim, **kwargs))
        elif g_conv == "gine":
            for _ in range(num_gnn_layers):
                if gin_mlp:
                    gin_nn = nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.ReLU(),
                        nn.Linear(hidden_dim, hidden_dim),
                    )
                else:
                    gin_nn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim))
                self.gnn_layers.append(
                    GINEConv(
                        nn=gin_nn, eps=0.0, train_eps=train_eps, edge_dim=1, **kwargs
                    )
                )
        elif g_conv == "gcn":
            for _ in range(num_gnn_layers):
                self.gnn_layers.append(GCNConv(hidden_dim, hidden_dim, **kwargs))
        elif g_conv == "transformer":
            for _ in range(num_gnn_layers):
                self.gnn_layers.append(TransformerConv(hidden_dim, hidden_dim, **kwargs))
        elif g_conv == "cheb":
            for _ in range(num_gnn_layers):
                self.gnn_layers.append(ChebConv(hidden_dim, hidden_dim,K=3, **kwargs))
        elif g_conv == "astgcn":
            num_dynamic_graphs = self.max_seq_len // self.resolution
            DEVICE = torch.device('cuda:1')
            backbone = {
                "K": K,
                "num_of_chev_filters": hidden_dim,
                "num_of_time_filters": hidden_dim,
                "time_conv_strides": 1,
                "add_time_residual": True,
            }
            for _ in range(num_gnn_layers):
                self.gnn_layers.append(ASTGCN_block(DEVICE,num_nodes, hidden_dim, num_dynamic_graphs, backbone,**kwargs))
        elif g_conv == "nognn":
            for _ in range(num_gnn_layers):
                self.gnn_layers.append(nn.Linear(hidden_dim,hidden_dim))
        else:
            raise NotImplementedError

        if activation_fn == "relu":
            self.activation = nn.ReLU()
        elif activation_fn == "leaky_relu":
            self.activation = nn.LeakyReLU()
        elif activation_fn == "elu":
            self.activation = nn.ELU()
        elif activation_fn == "gelu":
            self.activation = nn.GELU()
        else:
            raise NotImplementedError

        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(
        self, 
        data, 
        index=0,
        return_attention=False, 
        lengths=None,
        epoch=None,
        epoch_total=None,
    ):
        """
        Args:
            data: torch geometric data object
        """
        if index==0:
            x=data.x
        else:
            x = data.x[:,:,index-1:index]  # (batch * num_nodes, seq_len, 1)

        batch = x.shape[0] // self.num_nodes
        num_nodes = self.num_nodes
        _, seq_len, _ = x.shape
        batch_idx = data.batch

        if lengths is not None:
            lengths = torch.repeat_interleave(lengths, num_nodes, dim=0)
        # print(x)
        # temporal layer
        if self.temporal_model == "s4" or self.temporal_model == "liquid_s4":
            x = self.t_model(x, lengths)  # (batch * num_nodes, seq_len, hidden_dim)
        elif self.temporal_model == "s5" or self.temporal_model == "s6_embedding" or self.temporal_model == "s6_mamba" or self.temporal_model == "s6_block" or self.temporal_model == "simba" or self.temporal_model == "no":
            x = self.t_model(x)
        else:
            if lengths is not None:
                x = pack_padded_sequence(x, lengths, batch_first=True)
            x, _ = self.t_model(x)
            if lengths is not None:
                x, lengths = pad_packed_sequence(x)
        # print(x.shape)
        # get output with <resolution> as interval
        if lengths is None:
            x = x.view(
                batch, num_nodes, seq_len, -1
            )  # (batch, num_nodes, seq_len, hidden_dim)
            _, _, _, hidden_dim = x.shape
            x_tmp = []
            num_dynamic_graphs = int(self.max_seq_len // self.resolution)
            # print(num_dynamic_graphs)
            for t in range(num_dynamic_graphs):
                start = t * self.resolution
                stop = start + self.resolution
                curr_x = torch.mean(x[:, :, start:stop, :], dim=2)
                x_tmp.append(curr_x)
            x_tmp = torch.stack(
                x_tmp, dim=1
            )  # (batch, num_dynamic_graphs, num_nodes, hidden_dim)
            x = x_tmp.reshape(
                -1, num_nodes, hidden_dim
            )  # (batch * num_dynamic_graphs, num_nodes, hidden_dim)
            del x_tmp
        else:  # for variable lengths, mean pool over actual lengths
            x = torch.stack(
                [
                    torch.mean(out[:length, :], dim=0)
                    for out, length in zip(torch.unbind(x, dim=0), lengths)
                ],
                dim=0,
            )
            x = x.reshape(batch, num_nodes, -1)  # (batch, num_nodes, hidden_dim)
            num_dynamic_graphs = 1
        # print(x.shape)
        # get initial adj
        if self.use_prior:
            adj_mat = torch_geometric.utils.to_dense_adj(
                edge_index=data.edge_index, batch=data.batch, edge_attr=data.edge_attr
            )
        else:
            # knn cosine graph
            edge_index, edge_weight, adj_mat = get_knn_graph(
                x,
                self.K,
                dist_measure="cosine",
                undirected=self.undirected_graph,
            )
            edge_index = edge_index.to(x.device)
            edge_weight = edge_weight.to(x.device)
            adj_mat = adj_mat.to(x.device)
        # print(x)
        # learn adj mat
        attn_weight = self.attn_layers(
            x
        )  # (batch*num_dynamic_graphs, num_nodes, num_nodes)

        # to undirected
        if self.undirected_graph:
            attn_weight = (attn_weight + attn_weight.transpose(1, 2)) / 2
        raw_attn_weight = attn_weight.clone()
        # print("*******")
        # print(raw_attn_weight)

        # add residual
        if len(adj_mat.shape) == 2:
            adj_mat = torch.cat([adj_mat] * num_dynamic_graphs * batch, dim=0)
        elif len(adj_mat.shape) == 3 and (adj_mat.shape != attn_weight.shape):
            adj_mat = torch.cat([adj_mat] * num_dynamic_graphs, dim=0)
        
        # print(num_dynamic_graphs)
        
        # knn graph weight (aka residual weight) decay
        if self.decay_residual_weight:
            assert (epoch is not None) and (epoch_total is not None)
            residual_weight = calculate_cosine_decay_weight(
                max_weight=self.residual_weight, epoch=epoch, epoch_total=epoch_total, min_weight=0
            )
        else:
            residual_weight = self.residual_weight
        # add knn graph
        adj_mat = (
            residual_weight * adj_mat + (1 - residual_weight) * attn_weight
        )
        # import numpy as np
        # adj_mat=np.nan_to_num(adj_mat)

        # prune graph
        adj_mat = prune_adj_mat(
            adj_mat,
            num_nodes,
            method=self.prune_method,
            edge_top_perc=self.edge_top_perc,
            knn=self.K,
            thresh=self.thresh,
        )

        # print(x)
        # regularization loss
        reg_losses = self.regularization_loss(x, adj=adj_mat)

        # back to sparse graph
        edge_index, edge_weight = torch_geometric.utils.dense_to_sparse(adj_mat)

        # add self-loop
        edge_index, edge_weight = torch_geometric.utils.remove_self_loops(
            edge_index=edge_index, edge_attr=edge_weight
        )
        edge_index, edge_weight = torch_geometric.utils.add_self_loops(
            edge_index=edge_index,
            edge_attr=edge_weight,
            fill_value=1,
        )

        if self.g_conv == "astgcn":
            x = x.view(
                batch,num_dynamic_graphs, num_nodes, -1
            )  # (batch * num_dynamic_graphs * num_nodes, hidden_dim)
            x = x.permute(0,2,3,1)
            # print(x.shape)
            adj_mx = adj_mat.view(batch,num_dynamic_graphs,num_nodes,-1)
            for i in range(len(self.gnn_layers)):
                # gnn layer
                
                x = self.gnn_layers[i](
                    x, edge_index,edge_weight.reshape(-1, 1)
                )
                x = self.dropout(
                    self.activation(x)
                )  # (batch * num_dynamic_graphs * num_nodes, hidden_dim)
            x = x.permute(0,3,1,2)
        else:
            x = x.view(
                batch * num_dynamic_graphs * num_nodes, -1
            )  # (batch * num_dynamic_graphs * num_nodes, hidden_dim)
            # print(x.shape)
            for i in range(len(self.gnn_layers)):
                # gnn layer
                if self.g_conv == "gcn" or self.g_conv == "cheb":
                    x = self.gnn_layers[i](
                        x, edge_index=edge_index, edge_weight=edge_weight.reshape(-1, 1)
                    )
                elif self.g_conv == "nognn":
                    x = self.gnn_layers[i](x)
                else:
                    x = self.gnn_layers[i](
                        x, edge_index=edge_index, edge_attr=edge_weight.reshape(-1, 1)
                    )
                # x = self.dropout(
                #     self.activation(x)
                # )  # (batch * num_dynamic_graphs * num_nodes, hidden_dim)
            x = x.view(batch * num_dynamic_graphs, num_nodes, -1).view(
                batch, num_dynamic_graphs, num_nodes, -1
            )  # (batch, num_dynamic_graphs, num_nodes, hidden_dim)

        # temporal pool
        if self.temporal_pool == "last":
            x = x[:, -1, :, :]  # (batch, num_nodes, hidden_dim)
        elif self.temporal_pool == "mean":
            x = torch.mean(x, dim=1)
        else:
            raise NotImplementedError

        # graph pool
        if self.graph_pool == "sum":
            x = torch.sum(x, dim=1)  # (batch, hidden_dim)
        elif self.graph_pool == "mean":
            x = torch.mean(x, dim=1)
        elif self.graph_pool == "max":
            x, _ = torch.max(x, dim=1)
        else:
            raise NotImplementedError
        feat = x.clone()

        # classifier
        x = self.classifier(x)

        if return_attention:
            return (
                x,
                reg_losses,
                raw_attn_weight.reshape(
                    batch, num_dynamic_graphs, num_nodes, num_nodes
                ),
                adj_mat.reshape(batch, num_dynamic_graphs, num_nodes, num_nodes),
                feat
            )
        else:
            return x, reg_losses

    def regularization_loss(self, x, adj, reduce="mean"):
        """
        Referred to https://github.com/hugochan/IDGL/blob/master/src/core/model_handler.py#L1116
        """
        batch, num_nodes, _ = x.shape
        n = num_nodes

        loss = {}

        if "feature_smoothing" in self.regularizations:
            curr_loss = feature_smoothing(adj=adj, X=x) / (n**2)
            if reduce == "mean":
                loss["feature_smoothing"] = torch.mean(curr_loss)
            elif reduce == "sum":
                loss["feature_smoothing"] = torch.sum(curr_loss)
            else:
                loss["feature_smoothing"] = curr_loss

        if "degree" in self.regularizations:
            ones = torch.ones(batch, num_nodes, 1).to(x.device)
            curr_loss = -(1 / n) * torch.matmul(
                ones.transpose(1, 2), torch.log(torch.matmul(adj, ones))
            ).squeeze(-1).squeeze(-1)
            if reduce == "mean":
                loss["degree"] = torch.mean(curr_loss)
            elif reduce == "sum":
                loss["degree"] = torch.sum(curr_loss)
            else:
                loss["degree"] = curr_loss

        if "sparse" in self.regularizations:
            curr_loss = (
                1 / (n**2) * torch.pow(torch.norm(adj, p="fro", dim=(-1, -2)), 2)
            )

            if reduce == "mean":
                loss["sparse"] = torch.mean(curr_loss)
            elif reduce == "sum":
                loss["sparse"] = torch.sum(curr_loss)
            else:
                loss["sparse"] = curr_loss

        if "symmetric" in self.regularizations and self.undirected_graph:
            curr_loss = torch.norm(adj - adj.transpose(1, 2), p="fro", dim=(-1, -2))
            if reduce == "mean":
                loss["symmetric"] = torch.mean(curr_loss)
            elif reduce == "sum":
                loss["symmetric"] = torch.sum(curr_loss)
            else:
                loss["symmetric"] = curr_loss

        return loss