import sys
import os
import pytorch_lightning as pl
import pickle
import numpy as np
import h5py
import pywt
import pandas as pd
import torch
import torch_geometric
from scipy.fftpack import fft

from torch_geometric.loader import DataLoader
from torch_geometric.data import InMemoryDataset, Data, Dataset
from typing import Optional
from tqdm import tqdm
from collections import Counter
from data2.data_utils.general_data_utils import StandardScaler, ImbalancedDatasetSampler
from data2.preprocess.EEG_feature.src.NEURAL_py_EEG import utils
import scipy.sparse as sp
from scipy.sparse import linalg

# FILEMARKER_DIR = "data/file_markers_tuh_v1.5.2"

def computeFFT(signals, n):
    """
    Args:
        signals: EEG signals, (number of channels, number of data points)
        n: length of positive frequency terms of fourier transform
    Returns:
        FT: log amplitude of FFT of signals, (number of channels, number of data points)
        P: phase spectrum of FFT of signals, (number of channels, number of data points)
    """
    # fourier transform
    fourier_signal = fft(signals, n=n, axis=-1)  # FFT on the last dimension

    # only take the positive freq part
    idx_pos = int(np.floor(n / 2))
    fourier_signal = fourier_signal[:, :idx_pos]
    amp = np.abs(fourier_signal)
    amp[amp == 0.0] = 1e-8  # avoid log of 0

    FT = np.log(amp)
    P = np.angle(fourier_signal)

    return FT, P

def img_TimeFreq(data,fs, totalscal, wavename):

    fc = pywt.central_frequency(wavename)
    cparam = 2 * fc * totalscal
    scales = cparam / np.arange(totalscal, 0, -1)

    # 连续小波变换函数
    coefficients, frequencies = pywt.cwt(data, scales, wavename, 1/fs)

    # # 计算变换系数的幅度
    # amp = abs(coefficients)
    return coefficients, frequencies

def calculate_normalized_laplacian(adj):
    """
    # L = D^-1/2 (D-A) D^-1/2 = I - D^-1/2 A D^-1/2
    # D = diag(A 1)
    """
    adj = sp.coo_matrix(adj)
    d = np.array(adj.sum(1))
    d_inv_sqrt = np.power(d, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    normalized_laplacian = sp.eye(
        adj.shape[0]) - adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()
    return normalized_laplacian

def calculate_scaled_laplacian(adj_mx, lambda_max=2, undirected=True):
    """
    Scaled Laplacian for ChebNet graph convolution
    """
    if undirected:
        adj_mx = np.maximum.reduce([adj_mx, adj_mx.T])
    L = calculate_normalized_laplacian(adj_mx)  # L is coo matrix
    if lambda_max is None:
        lambda_max, _ = linalg.eigsh(L, 1, which='LM')
        lambda_max = lambda_max[0]
    # L = sp.csr_matrix(L)
    M, _ = L.shape
    I = sp.identity(M, format='coo', dtype=L.dtype)
    L = (2 / lambda_max * L) - I
    # return L.astype(np.float32)
    return L.tocoo()

FILEMARKER_DIR = '/home/lixinying/ss/ss_model/data2/file_markers_tuh_v201_new/'
class TUHDataset(InMemoryDataset):
    def __init__(
        self,
        root,
        raw_data_path,
        file_marker,
        split,
        seq_len,
        num_nodes,
        adj_mat_dir,
        sampling_freq=200,
        preprocess=None,
        scaler=None,
        transform=None,
        pre_transform=None,
        repreproc=False,
    ):
        self.root = root
        self.sampling_rate = sampling_freq
        self.raw_data_path = raw_data_path
        self.file_marker = file_marker
        self.split = split
        self.seq_len = seq_len
        self.num_nodes = num_nodes
        self.adj_mat_dir = adj_mat_dir
        self.scaler = scaler
        self.preprocess = preprocess

        self.df_file = file_marker
        self.file_names = self.df_file["file_name"].tolist()
        self.labels = self.df_file["is_seizure"].tolist()
        self.clip_idxs = self.df_file["clip_index"].tolist()

        # process
        super().__init__(root, transform, pre_transform)

    @property
    def raw_file_names(self):
        return [
            os.path.join(self.raw_data_path, fn)
            for fn in os.listdir(self.raw_data_path)
        ]

    @property
    def processed_file_names(self):
        return ["{}_{}.pt".format(self.file_names[idx].split(".h5")[0], self.clip_idxs[idx]) for idx in range(len(self.df_file))]

    def len(self):
        return len(self.file_names)

    def _get_combined_graph(self):
        with open(self.adj_mat_dir, "rb") as pf:
            adj_mat = pickle.load(pf)
            adj_mat = adj_mat[-1]
        return adj_mat
    
    def _compute_supports(self,adj_mat,filter_type="laplacian"):
        """
        Comput supports
        """
        supports = []
        supports_mat = []
        if filter_type == "laplacian":  # ChebNet graph conv
            supports_mat.append(
                calculate_scaled_laplacian(adj_mat, lambda_max=None))
        for support in supports_mat:
            supports.append(torch.FloatTensor(support.toarray()))
        return supports

    def get_labels(self):
        return torch.FloatTensor(self.labels)

    def process(self):
        for idx in tqdm(range(len(self.file_names))):

            h5_file_name = self.file_names[idx]
            y = self.labels[idx]
            clip_idx = int(self.df_file.iloc[idx]["clip_index"])

            writeout_fn = h5_file_name.split(".h5")[0] + "_" + str(clip_idx)

            if os.path.exists(
                os.path.join(self.processed_dir, "{}.pt".format(writeout_fn))
            ):
                continue

            with h5py.File(os.path.join(self.raw_data_path, h5_file_name), "r") as hf:
                x = hf["resampled_signal"][()]  # (num_nodes, time * freq)
            time_start_idx = clip_idx * int(self.sampling_rate * self.seq_len)
            time_end_idx = time_start_idx + int(self.sampling_rate * self.seq_len)
            # print(x.shape)
            # print(time_start_idx)
            # print(time_end_idx)
            x = x[:, time_start_idx:time_end_idx,]  # (num_nodes, seq_len*freq)
            # print(x.shape)
            assert x.shape[1] == self.sampling_rate * self.seq_len

            # get edge index
            adj_mat = self._get_combined_graph()
            edge_index, edge_weight = torch_geometric.utils.dense_to_sparse(
                torch.FloatTensor(adj_mat)
            )

            supports = self._compute_supports(adj_mat)

            # pyg graph
            if self.preprocess=="no_pre" or self.preprocess=="fft" or self.preprocess=="time_freq":
                x = torch.FloatTensor(x).unsqueeze(-1)  # (num_nodes, seq_len*freq, 1)
            else:
                x = torch.FloatTensor(x)
            y = torch.FloatTensor([y])
            seq_len = torch.LongTensor([self.seq_len])
            # if self.preprocess == "time_freq":
            #     x_fft = list()
            #     x = np.array(x)
            #     # print(x[0,:,0].shape)
            #     for i in range(x.shape[0]):
            #         coff,freq = img_TimeFreq(x[i,:,0],200, 30, 'morl')
            #         x_fft.append(coff.transpose(0,1))
            #     x_fft = np.array(x_fft).transpose(0,2,1)
            #     x = torch.FloatTensor(x_fft)

            data = Data(
                x=x,
                edge_index=edge_index.contiguous(),
                edge_attr=edge_weight,
                y=y,
                seq_len = seq_len,
                supports=supports,
                adj_mat=torch.FloatTensor(adj_mat).unsqueeze(0),
            )

            data.writeout_fn = writeout_fn

            torch.save(
                data,
                os.path.join(self.processed_dir, "{}.pt".format(writeout_fn)),
            )

    def get(self, idx, preprocess='no_pre'):

        h5_file_name = self.file_names[idx]
        preprocess = self.preprocess
        y = self.labels[idx]
        clip_idx = int(self.df_file.iloc[idx]["clip_index"])

        writeout_fn = h5_file_name.split(".h5")[0] + "_" + str(clip_idx)

        data = torch.load(os.path.join(self.processed_dir, "{}.pt".format(writeout_fn)))

        if self.scaler is not None:
            # standardize
            data.x = self.scaler.transform(data.x)

        if preprocess == "time_freq":
            x_fft = list()
            x = np.array(data.x)
            # print(x[0,:,0].shape)
            for i in range(x.shape[0]):
                coff,freq = img_TimeFreq(x[i,:,0],200, 30, 'morl')
                x_fft.append(coff.transpose(0,1))
            x_fft = np.array(x_fft).transpose(0,2,1)
            data.x = torch.FloatTensor(x_fft)
        # elif preprocess == "reeg":
        #     x = np.array(data.x)
        #     # print(x[0,:,0].shape)
        #     F3db_lowpass = [4,8,13,30] #δ，θ，α，β，γ
        #     F3db_highpass = [0.5,4,8,13]
        #     reeg_list = list()
        #     for freq_idx in range(len(F3db_lowpass)):
        #         signal_preprocessed = list()
        #         for i in range(x.shape[0]):
        #             signal_filtered, inans = utils.filter_butterworth_withnans(x[i,:,0], 200, F3db_lowpass[freq_idx], F3db_highpass[freq_idx], 5)
        #             reeg = rEEG.gen_rEEG(signal_filtered,0,0.25,'rect',200,0,'reeg')
        #             signal_preprocessed.append(reeg)
        #         reeg_list.append(signal_preprocessed)
        #     data.x = np.array(reeg_list).transpose(1,2,0) #19*48*4 
        #     data.x = torch.FloatTensor(data.x)
        elif preprocess == "no_pre":
            x = np.array(data.x)
            signal_preprocessed = list()
            for i in range(x.shape[0]): #19*2400*1
                signal_filtered, inans = utils.filter_butterworth_withnans(x[i,:,0], 200, 30, 0.5, 5)
                signal_preprocessed.append(signal_filtered)
        #     if preprocess == "fft":
        #         x_fft, _ = computeFFT(np.array(signal_preprocessed), n=int(200 * self.seq_len))
        #         data.x = torch.FloatTensor(x_fft).unsqueeze(-1)
        #     else:
            data.x = torch.FloatTensor(np.array(signal_preprocessed)).unsqueeze(-1)
        # print(data.x.shape)

        return data


class TUH_DataModule(pl.LightningDataModule):
    def __init__(
        self,
        raw_data_path,
        preproc_save_dir,
        seq_len,
        num_nodes,
        train_batch_size,
        test_batch_size,
        num_workers,
        preprocess,
        sampling_freq=200,
        adj_mat_dir=None,
        standardize=True,
        balanced_sampling=False,
        pin_memory=False,
    ):
        super().__init__()

        self.raw_data_path = raw_data_path
        self.sampling_freq = sampling_freq
        self.preproc_save_dir = preproc_save_dir
        self.seq_len = seq_len
        self.num_nodes = num_nodes
        self.train_batch_size = train_batch_size
        self.test_batch_size = test_batch_size
        self.num_workers = num_workers
        self.adj_mat_dir = adj_mat_dir
        self.standardize = standardize
        self.balanced_sampling = balanced_sampling
        self.pin_memory = pin_memory
        self.preprocess = preprocess

        self.file_markers = {}
        for split in ["train", "val", "test"]:
            self.file_markers[split] = pd.read_csv(
                os.path.join(
                    # FILEMARKER_DIR, "{}Set_seq2seq_{}s.csv".format(split, seq_len),
                    FILEMARKER_DIR, "{}_file_markers_{}s.csv".format(split, int(seq_len)),
                ),
            )
        
        if preprocess=="time_freq" or preprocess=="no_pre":
            standardize=False

        if standardize:
            train_files = list(set(self.file_markers["train"]["file_name"].tolist()))
            raw_data_path_tmp = raw_data_path
            train_files = [os.path.join(raw_data_path_tmp, fn) for fn in train_files]
            self.mean, self.std = self._compute_mean_std(
                train_files, num_nodes=num_nodes
            )
            # self.mean = self.mean[:,-1:,:]
            # self.std = self.std[:,-1:,:]
            print("mean:", self.mean.shape)

            self.scaler = StandardScaler(mean=self.mean, std=self.std)
        else:
            self.scaler = None

        self.train_dataset = TUHDataset(
            root=self.preproc_save_dir,
            raw_data_path=self.raw_data_path,
            file_marker=self.file_markers["train"],
            split="train",
            sampling_freq=self.sampling_freq,
            seq_len=self.seq_len,
            num_nodes=self.num_nodes,
            preprocess=self.preprocess,
            adj_mat_dir=self.adj_mat_dir,
            scaler=self.scaler,
            transform=None,
            pre_transform=None,
        )

        self.val_dataset = TUHDataset(
            root=self.preproc_save_dir,
            raw_data_path=self.raw_data_path,
            file_marker=self.file_markers["val"],
            split="val",
            seq_len=self.seq_len,
            sampling_freq=self.sampling_freq,
            num_nodes=self.num_nodes,
            preprocess=self.preprocess,
            adj_mat_dir=self.adj_mat_dir,
            scaler=self.scaler,
            transform=None,
            pre_transform=None,
        )

        self.test_dataset = TUHDataset(
            root=self.preproc_save_dir,
            raw_data_path=self.raw_data_path,
            file_marker=self.file_markers["test"],
            split="test",
            seq_len=self.seq_len,
            num_nodes=self.num_nodes,
            sampling_freq=self.sampling_freq,
            preprocess=self.preprocess,
            adj_mat_dir=self.adj_mat_dir,
            scaler=self.scaler,
            transform=None,
            pre_transform=None,
        )

    def train_dataloader(self):

        if self.balanced_sampling:
            num_pos = torch.sum(self.train_dataset.get_labels() == 1)
            sampler = ImbalancedDatasetSampler(
                dataset=self.train_dataset,
                num_samples=num_pos * 2,
                replacement=False,
            )
            shuffle = False
            # class_counts = list(
            #     Counter(self.train_dataset.get_labels().cpu().numpy()).values()
            # )
            # # print(class_counts)
            # min_samples = np.min(np.array(class_counts))
            # sampler = ImbalancedDatasetSampler(
            #     dataset=self.train_dataset,
            #     num_samples=min_samples * 5,
            #     replacement=False,
            # )
            # shuffle = False

        else:
            sampler = None
            shuffle = True

        train_dataloader = DataLoader(
            dataset=self.train_dataset,
            sampler=sampler,
            shuffle=shuffle,
            batch_size=self.train_batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=True,
        )
        return train_dataloader

    def val_dataloader(self):

        val_dataloader = DataLoader(
            dataset=self.val_dataset,
            shuffle=False,
            batch_size=self.test_batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=True,
        )
        return val_dataloader

    def test_dataloader(self):

        test_dataloader = DataLoader(
            dataset=self.test_dataset,
            shuffle=False,
            batch_size=self.test_batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=True,
        )
        return test_dataloader

    def _compute_mean_std(self, train_files, num_nodes=19):
        if self.preprocess == "no_pre" or self.preprocess=="fft":
            if ".h5" in train_files[0]:
                count = 0
                signal_sum = np.zeros((num_nodes))
                signal_sum_sqrt = np.zeros((num_nodes))
                print("Computing mean and std of training data...")
                for idx in tqdm(range(len(train_files))):
                    with h5py.File(train_files[idx], "r") as hf:
                        signal = hf["resampled_signal"][()]  # (num_nodes, time * freq)
                # print(signal.shape)
                    signal_sum += signal.sum(axis=-1)
                    signal_sum_sqrt += (signal**2).sum(axis=-1)
                    count += signal.shape[-1]
                total_mean = signal_sum / count
                total_var = (signal_sum_sqrt / count) - (total_mean**2)
                total_std = np.sqrt(total_var)
            else:
                raise NotImplementedError

            return np.expand_dims(np.expand_dims(total_mean, -1), -1), np.expand_dims(
                np.expand_dims(total_std, -1), -1
            )
        elif self.preprocess=="reeg":
            feature_dim=4
            if ".h5" in train_files[0]:
                total_mean = np.zeros((num_nodes,feature_dim))
                total_std = np.zeros((num_nodes,feature_dim))
                # print(total_mean.shape)
                for i in range(feature_dim):
                    count = 0
                    signal_sum = np.zeros((num_nodes))
                    signal_sum_sqrt = np.zeros((num_nodes))
                    print("Computing mean and std of training data...")
                    for idx in tqdm(range(len(train_files))):
                        with h5py.File(train_files[idx], "r") as hf:
                            signal = hf["resampled_signal"][()]  # (num_nodes, time * freq)
                        # print(signal.shape)
                        signal_sum += signal[:,:,i].sum(axis=-1)
                        signal_sum_sqrt += (signal[:,:,i]**2).sum(axis=-1)
                        count += signal.shape[1]
                    total_mean[:,i] = signal_sum / count
                    total_var = (signal_sum_sqrt / count) - (total_mean[:,i]**2)
                    total_std[:,i] = np.sqrt(total_var)
            else:
                raise NotImplementedError
            
            return np.expand_dims(total_mean, -1), np.expand_dims(total_std, -1)
        else:
            if ".h5" in train_files[0]:
                count = 0
                signal_sum = np.zeros((num_nodes))
                signal_sum_sqrt = np.zeros((num_nodes))
                print("Computing mean and std of training data...")
                for idx in tqdm(range(len(train_files))):
                    with h5py.File(train_files[idx], "r") as hf:
                        signal = hf["resampled_signal"][()]  # (num_nodes, time * freq,30)
                # print(signal.shape)
                    signal_sum += signal.sum(axis=-1).sum(axis=-1)
                    signal_sum_sqrt += (signal**2).sum(axis=-1).sum(axis=-1)
                    count += signal.shape[-1]
                total_mean = signal_sum / count
                total_var = (signal_sum_sqrt / count) - (total_mean**2)
                total_std = np.sqrt(total_var)
            else:
                raise NotImplementedError

            return np.expand_dims(np.expand_dims(total_mean, -1), -1), np.expand_dims(
                np.expand_dims(total_std, -1), -1
            )

    def teardown(self, stage=None):
        # clean up after fit or test
        # called on every process in DDP
        pass
