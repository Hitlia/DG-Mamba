import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.sparse.linalg import eigs
from torch_geometric.nn import ChebConv


class Spatial_Attention_layer(nn.Module):
    """
    compute spatial attention scores
    """
    def __init__(self, DEVICE, num_of_vertices, num_of_features, num_of_timesteps):
        """
        Compute spatial attention scores
        :param num_of_vertices: int
        :param num_of_features: int
        :param num_of_timesteps: int
        """
        super(Spatial_Attention_layer, self).__init__()

        self.W_1 = torch.randn(num_of_timesteps, requires_grad=True).to(DEVICE)
        self.W_2 = torch.randn(num_of_features, num_of_timesteps, requires_grad=True).to(DEVICE)
        self.W_3 = torch.randn(num_of_features, requires_grad=True).to(DEVICE)
        self.b_s = torch.randn(1, num_of_vertices, num_of_vertices, requires_grad=True).to(DEVICE)
        self.V_s = torch.randn(num_of_vertices, num_of_vertices, requires_grad=True).to(DEVICE)

    def forward(self, x):
        """
        Parameters
        ----------
        x: tensor, x^{(r - 1)}_h,
           shape is (batch_size, N, C_{r-1}, T_{r-1})

           initially, N == num_of_vertices (V)

        Returns
        ----------
        S_normalized: tensor, S', spatial attention scores
                      shape is (batch_size, N, N)

        """
        # get shape of input matrix x
        # batch_size, num_of_vertices, num_of_features, num_of_timesteps = x.shape
        # The shape of x could be different for different layer, especially the last two dimensions

        # compute spatial attention scores
        # shape of lhs is (batch_size, V, T)
        lhs = torch.matmul(torch.matmul(x, self.W_1), self.W_2)

        # shape of rhs is (batch_size, T, V)
        # rhs = torch.matmul(self.W_3, x.transpose((2, 0, 3, 1)))
        rhs = torch.matmul(x.permute((0, 3, 1, 2)), self.W_3)  # do we need to do transpose??

        # shape of product is (batch_size, V, V)
        product = torch.matmul(lhs, rhs)

        S = torch.matmul(self.V_s, torch.sigmoid(product + self.b_s))

        # normalization
        S = S - torch.max(S, 1, keepdim=True)[0]
        exp = torch.exp(S)
        S_normalized = exp / torch.sum(exp, 1, keepdim=True)
        return S_normalized

def cheb_polynomial(L_tilde, K):
    '''
    compute a list of chebyshev polynomials from T_0 to T_{K-1}

    Parameters
    ----------
    L_tilde: scaled Laplacian, np.ndarray, shape (N, N)

    K: the maximum order of chebyshev polynomials

    Returns
    ----------
    cheb_polynomials: list[np.ndarray], length: K, from T_0 to T_{K-1}

    '''

    N = L_tilde.shape[0]

    cheb_polynomials = [torch.from_numpy(np.identity(N)), L_tilde.clone()]

    for i in range(2, K):
        cheb_polynomials.append(
            2 * L_tilde * cheb_polynomials[i - 1] - cheb_polynomials[i - 2])

    return cheb_polynomials

def scaled_Laplacian(W):
    '''
    compute \tilde{L}

    Parameters
    ----------
    W: np.ndarray, shape is (N, N), N is the num of vertices

    Returns
    ----------
    scaled_Laplacian: np.ndarray, shape (N, N)

    '''
    assert W.shape[0] == W.shape[1]

    D = torch.diag(torch.sum(W, axis=1)).to(W.device) 

    L = D - W
    # print(L)
    L[torch.isinf(L)] = 0.0

    lambda_max = torch.linalg.eig(L)[0].real

    return (2 * L) / lambda_max - torch.from_numpy(np.identity(W.shape[0])).to(W.device) 

def get_cheb_polynomials(device,adj_mat,K):
    (batch_size,timestep,num_node,num_node1) = adj_mat.shape
    cheb_polynomials = torch.zeros(batch_size,K,num_node,num_node1,timestep).to(device) 
    for j in range(batch_size):
        for t in range(timestep):
            adj_mx = adj_mat[j, t, :, :]
            # print(adj_mx)
            L_tilde = scaled_Laplacian(adj_mx)
            cheb_polynomials[j,:,:,:,t] = torch.tensor([i.cpu().detach().numpy() for i in cheb_polynomial(L_tilde, K)], dtype=torch.float32).to(device)
    return cheb_polynomials


class cheb_conv_with_SAt(nn.Module):
    """
    K-order chebyshev graph convolution with Spatial Attention scores
    """

    def __init__(self, DEVICE, num_of_filters, K, num_of_features):
        """
        Parameters
        ----------
        num_of_filters: int

        num_of_features: int, num of input features

        K: int, up K - 1 order chebyshev polynomials
                will be used in this convolution

        """
        super(cheb_conv_with_SAt, self).__init__()
        self.K = K
        self.num_of_filters = num_of_filters
        self.device = DEVICE

        self.Theta = torch.randn(self.K, num_of_features, num_of_filters, requires_grad=True).to(DEVICE)

    def forward(self, x, spatial_attention,adj_mat):
        """
        Chebyshev graph convolution operation

        Parameters
        ----------
        x: mx.ndarray, graph signal matrix
           shape is (batch_size, N, F, T_{r-1}), F is the num of features

        spatial_attention: mx.ndarray, shape is (batch_size, N, N)
                           spatial attention scores

        Returns
        ----------
        mx.ndarray, shape is (batch_size, N, self.num_of_filters, T_{r-1})

        """
        (batch_size, num_of_vertices,
         num_of_features, num_of_timesteps) = x.shape
        
        cheb_polynomials = get_cheb_polynomials(self.device,adj_mat,self.K)
        self.cheb_polynomials = cheb_polynomials

        outputs = []
        for time_step in range(num_of_timesteps):
            # shape is (batch_size, V, F)
            graph_signal = x[:, :, :, time_step]
            output = torch.zeros(batch_size, num_of_vertices,
                                 self.num_of_filters).to(self.device)  # do we need to set require_grad=True?
            for k in range(self.K):
                # shape of T_k is (V, V)
                T_k = self.cheb_polynomials[:,k,:,:,time_step]
                T_k_with_at = torch.zeros(batch_size,num_of_vertices,num_of_vertices).to(self.device)

                # shape of T_k_with_at is (batch_size, V, V)
                for i in range(batch_size):
                    T_k_with_at[i] = T_k[i] * spatial_attention[i]

                # shape of theta_k is (F, num_of_filters)
                # theta_k = self.Theta.data()[k]
                theta_k = self.Theta[k]

                # shape is (batch_size, V, F)
                # rhs = nd.batch_dot(T_k_with_at.transpose((0, 2, 1)),  # why do we need to transpose?
                #                    graph_signal)
                rhs = torch.matmul(T_k_with_at.permute((0, 2, 1)),
                                   graph_signal)

                output = output + torch.matmul(rhs, theta_k)
            # outputs.append(output.expand_dims(-1))
            outputs.append(torch.unsqueeze(output, -1))
        return F.relu(torch.cat(outputs, dim=-1))


class Temporal_Attention_layer(nn.Module):
    """
    compute temporal attention scores
    """

    def __init__(self, DEVICE,num_of_vertices, num_of_features, num_of_timesteps):
        """
        Temporal Attention Layer
        :param num_of_vertices: int
        :param num_of_features: int
        :param num_of_timesteps: int
        """
        super(Temporal_Attention_layer, self).__init__()

        global device
        self.U_1 = torch.randn(num_of_vertices, requires_grad=True).to(DEVICE)
        self.U_2 = torch.randn(num_of_features, num_of_vertices, requires_grad=True).to(DEVICE)
        self.U_3 = torch.randn(num_of_features, requires_grad=True).to(DEVICE)
        self.b_e = torch.randn(1, num_of_timesteps, num_of_timesteps, requires_grad=True).to(DEVICE)
        self.V_e = torch.randn(num_of_timesteps, num_of_timesteps, requires_grad=True).to(DEVICE)

    def forward(self, x):
        """
        Parameters
        ----------
        x: torch.tensor, x^{(r - 1)}_h
                       shape is (batch_size, V, C_{r-1}, T_{r-1})

        Returns
        ----------
        E_normalized: torch.tensor, S', spatial attention scores
                      shape is (batch_size, T_{r-1}, T_{r-1})

        """
        # _, num_of_vertices, num_of_features, num_of_timesteps = x.shape
        # N == batch_size
        # V == num_of_vertices
        # C == num_of_features
        # T == num_of_timesteps

        # compute temporal attention scores
        # shape of lhs is (N, T, V)
        lhs = torch.matmul(torch.matmul(x.permute(0, 3, 2, 1), self.U_1),
                           self.U_2)

        # shape is (batch_size, V, T)
        # rhs = torch.matmul(self.U_3, x.transpose((2, 0, 1, 3)))
        rhs = torch.matmul(x.permute((0, 1, 3, 2)), self.U_3)  # Is it ok to switch the position?

        product = torch.matmul(lhs, rhs)  # wd: (batch_size, T, T)

        # (batch_size, T, T)
        E = torch.matmul(self.V_e, torch.sigmoid(product + self.b_e))

        # normailzation
        E = E - torch.max(E, 1, keepdim=True)[0]
        exp = torch.exp(E)
        E_normalized = exp / torch.sum(exp, 1, keepdim=True)
        return E_normalized


class ASTGCN_block(nn.Module):
    def __init__(self, DEVICE,num_of_vertices, num_of_features, num_of_timesteps, backbone):
        """
        Parameters
        ----------
        backbone: dict, should have 6 keys,
                        "K",
                        "num_of_chev_filters",
                        "num_of_time_filters",
                        "time_conv_kernel_size",  # wd: never used?? Actually there is no such key in backbone...
                        "time_conv_strides",
                        "cheb_polynomials"
        """
        super(ASTGCN_block, self).__init__()

        num_of_chev_filters = backbone['num_of_chev_filters']
        num_of_time_filters = backbone['num_of_time_filters']
        time_conv_strides = backbone['time_conv_strides']
        K = backbone['K']
        self.device = DEVICE

        self.SAt = Spatial_Attention_layer(DEVICE,num_of_vertices, num_of_features, num_of_timesteps)

        # self.cheb_conv_SAt = cheb_conv_with_SAt(
        #     DEVICE,
        #     num_of_filters=num_of_chev_filters,
        #     K=K,
        #     num_of_features=num_of_features)
        
        self.cheb_conv_SAt = ChebConv(in_channels = num_of_features,out_channels = num_of_chev_filters,K=K)

        self.TAt = Temporal_Attention_layer(DEVICE,num_of_vertices, num_of_features, num_of_timesteps)

        self.time_conv = nn.Conv2d(
            in_channels=num_of_chev_filters,
            out_channels=num_of_time_filters,
            kernel_size=(1, 3),
            stride=(1, time_conv_strides),
            padding=(0, 1))

        self.residual_conv = nn.Conv2d(
            in_channels=num_of_features,
            out_channels=num_of_time_filters,
            kernel_size=(1, 1),
            stride=(1, time_conv_strides))

        self.ln = nn.LayerNorm(num_of_time_filters)

    def forward(self, x, edge_index,edge_weight):
        """
        Parameters
        ----------
        x: torch.tensor, shape is (batch_size, N, C_{r-1}, T_{r-1})

        Returns
        ----------
        torch.tensor, shape is (batch_size, N, num_of_time_filters, T_{r-1})

        """
        (batch_size, num_of_vertices,
         num_of_features, num_of_timesteps) = x.shape

        # shape of temporal_At: (batch_size, num_of_timesteps, num_of_timesteps)
        temporal_At = self.TAt(x)

        x_TAt = torch.matmul(x.reshape(batch_size, -1, num_of_timesteps),
                             temporal_At) \
            .reshape(batch_size, num_of_vertices,
                     num_of_features, num_of_timesteps)

        # cheb gcn with spatial attention
        # (batch_size, num_of_vertices, num_of_vertices)
        spatial_At = self.SAt(x_TAt)

        x_SAt = torch.matmul(spatial_At,
                             x.reshape(batch_size, num_of_vertices, -1)) \
            .reshape(batch_size, num_of_vertices,
                     num_of_features, num_of_timesteps)
        # print(x_SAt.shape)
        x_SAt = x_SAt.permute(0,1,3,2).reshape(batch_size*num_of_vertices*num_of_timesteps,-1)
        # print(x_SAt.shape)
        spatial_gcn = self.cheb_conv_SAt(x_SAt,edge_index,edge_weight)
        # print(spatial_gcn.shape)
        spatial_gcn = spatial_gcn.reshape(batch_size,num_of_vertices,num_of_timesteps,-1).permute(0,1,3,2)
        # print(spatial_gcn.shape)

        # x_cheb = x.permute(0,1,3,2)
        # x_cheb = x_cheb.view(
        #         batch_size * num_of_timesteps * num_of_vertices, -1
        #     ) 
        # spatial_gcn = self.cheb_conv_SAt(x_cheb,edge_index,edge_weight)
        # spatial_gcn = spatial_gcn.view(batch_size,num_of_vertices,num_of_timesteps,-1)
        # spatial_gcn = spatial_gcn.permute(0,1,3,2)

        # (batch_size, num_of_vertices, num_of_features, num_of_timesteps)
        # spatial_gcn = self.cheb_conv_SAt(x, spatial_At,adj_mat)

        # convolution along time axis
        # (batch_size, num_of_vertices, num_of_time_filters, num_of_timesteps)
        time_conv_output = (self.time_conv(spatial_gcn.permute(0, 2, 1, 3))
                            .permute(0, 2, 1, 3))

        # residual shortcut
        # (batch_size, num_of_vertices, num_of_time_filters, num_of_timesteps)
        x_residual = (self.residual_conv(x.permute(0, 2, 1, 3))
                      .permute(0, 2, 1, 3))

        # (batch_size, num_of_vertices, num_of_time_filters, num_of_timesteps)
        # relued = F.relu(spatial_gcn)
        relued = F.relu(x_residual + time_conv_output)
        return self.ln(relued.permute(0, 1, 3, 2)).permute(0, 1, 3, 2)
