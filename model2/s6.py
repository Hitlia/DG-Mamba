import torch
import torch.nn as nn
import torch.nn.functional as F
from model2.mamba_ssm.models.mixer_seq_simple import MixerModel1,  MixerModel, MambaModel
# from model2.mamba_ssm.models.mixer_seq_simple import MambaModel

class S6(nn.Module):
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
        temporal_model="s6_block",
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
        self.decay_residual_weight = decay_residual_weight

        # temporal layer
        if temporal_model == "s6_mamba":
            self.t_model = MambaModel(
                d_input=input_dim,
                d_model=hidden_dim,
                n_layer=num_temporal_layers,
            )
        elif temporal_model == "s6_block":
            self.t_model = MixerModel1(
                d_input=input_dim,
                d_model=hidden_dim,
                n_layer=num_temporal_layers,
                # rms_norm = True
                # residual_in_fp32 = True
                # fused_add_norm = True
            )
        elif temporal_model == "s6_embedding":
            self.t_model = MixerModel(
                d_input=input_dim,
                d_model=hidden_dim,
                n_layer=num_temporal_layers,
                # rms_norm = True
                # residual_in_fp32 = True
                # fused_add_norm = True
            )
        else:
            raise NotImplementedError
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(
        self, 
        data, 
        return_attention=False, 
        lengths=None,
        epoch=None,
        epoch_total=None,
    ):
        """
        Args:
            data: torch geometric data object
        """
        x = data.x  # (batch * num_nodes, seq_len, 1)
        batch = x.shape[0] // self.num_nodes
        num_nodes = self.num_nodes
        _, seq_len, _ = x.shape
        batch_idx = data.batch

        if lengths is not None:
            lengths = torch.repeat_interleave(lengths, num_nodes, dim=0)

        # temporal layer
        if self.temporal_model == "s6_mamba" or self.temporal_model == "s6_block" or self.temporal_model == "s6_embedding":
            x = self.t_model(x).float()

        x = x.view(batch, num_nodes, seq_len, -1)

        if self.temporal_pool == "last":
            x = x[:, :, -1, :]  # (batch, num_nodes, hidden_dim)
        elif self.temporal_pool == "mean":
            x = torch.mean(x, dim=2)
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

        # classifier
        x = self.classifier(x)
        
        return x