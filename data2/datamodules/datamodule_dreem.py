import sys
# import git
import os
import pytorch_lightning as pl
import pickle
import numpy as np
import h5py
import pandas as pd
import torch
import torch_geometric
from scipy.fftpack import fft

from collections import Counter
from torch_geometric.loader import DataLoader
from torch_geometric.data import InMemoryDataset, Data, Dataset
from typing import Optional
from scipy.signal import correlate
from tqdm import tqdm
import pywt
import scipy.sparse as sp
from scipy.sparse import linalg

from constants2 import DODH_CHANNELS
from data2.data_utils.general_data_utils import StandardScaler, ImbalancedDatasetSampler
from data2.data_utils.sleep_data_utils import read_dreem_data
# from data2.preprocess.EEG_feature.src.NEURAL_py_EEG import utils

DODH_FILEMARKER_DIR = "data2/file_markers_dodh_3stage"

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

def reorder_channels(channels, dataset_name):

    if dataset_name == "dodh":
        channel_idxs = np.array([channels.index(ch) for ch in DODH_CHANNELS])
    else:
        raise NotImplementedError

    return channel_idxs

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

def keep_topk(adj_mat, top_k=3, directed=True):
    """ "
    Helper function to sparsen the adjacency matrix by keeping top-k neighbors
    for each node.
    Args:
        adj_mat: adjacency matrix, shape (num_nodes, num_nodes)
        top_k: int
        directed: whether or not a directed graph
    Returns:
        adj_mat: sparse adjacency matrix, directed graph
    """
    # Set values that are not of top-k neighbors to 0:
    adj_mat_noSelfEdge = adj_mat.copy()
    for i in range(adj_mat_noSelfEdge.shape[0]):
        adj_mat_noSelfEdge[i, i] = 0

    top_k_idx = (-adj_mat_noSelfEdge).argsort(axis=-1)[:, :top_k]

    mask = np.eye(adj_mat.shape[0], dtype=bool)
    for i in range(0, top_k_idx.shape[0]):
        for j in range(0, top_k_idx.shape[1]):
            mask[i, top_k_idx[i, j]] = 1
            if not directed:
                mask[top_k_idx[i, j], i] = 1  # symmetric

    adj_mat = mask * adj_mat
    return adj_mat

def comp_xcorr(x, y, mode="valid", normalize=True):
    """
    Compute cross-correlation between 2 1D signals x, y
    Args:
        x: 1D array
        y: 1D array
        mode: 'valid', 'full' or 'same',
            refer to https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.correlate.html
        normalize: If True, will normalize cross-correlation
    Returns:
        xcorr: cross-correlation of x and y
    """
    xcorr = correlate(x, y, mode=mode)
    # the below normalization code refers to matlab xcorr function
    cxx0 = np.sum(np.absolute(x) ** 2)
    cyy0 = np.sum(np.absolute(y) ** 2)
    if normalize and (cxx0 != 0) and (cyy0 != 0):
        scale = (cxx0 * cyy0) ** 0.5
        xcorr /= scale
    return xcorr


class DreemDataset(Dataset):
    def __init__(
        self,
        root,
        raw_data_path,
        file_marker,
        split,
        dataset_name,
        freq,
        preprocess,
        scaler=None,
        transform=None,
        pre_transform=None,
    ):
        self.root = root
        self.preprocess = preprocess
        self.raw_data_path = raw_data_path
        self.file_marker = file_marker
        self.split = split
        self.seq_len = 30  # hard-coded
        self.num_nodes = len(DODH_CHANNELS)
        self.scaler = scaler
        self.dataset_name = dataset_name
        self.freq = freq

        self.df_file = file_marker
        self.records = self.df_file["record_id"].tolist()
        self.labels = self.df_file["label"].tolist()
        self.clip_idxs = self.df_file["clip_index"].tolist()

        # process
        super().__init__(root, transform, pre_transform)

    @property
    def raw_file_names(self):
        return [
            os.path.join(self.raw_data_path, fn)
            for fn in os.listdir(self.raw_data_path)
        ]

    def len(self):
        return len(self.df_file)

    def get_labels(self):
        return torch.FloatTensor(self.labels)
    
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
    
    def _get_indiv_graphs(self, eeg_clip, swap_nodes=None):
        """
        Compute adjacency matrix for correlation graph
        Args:
            eeg_clip: shape (seq_len, num_nodes, input_dim)
            swap_nodes: list of swapped node index
        Returns:
            adj_mat: adjacency matrix, shape (num_nodes, num_nodes)
        """
        num_sensors = len(DODH_CHANNELS)
        adj_mat = np.eye(num_sensors, num_sensors,
                            dtype=np.float32)  # diagonal is 1

        # (num_nodes, seq_len, input_dim)
        eeg_clip = np.transpose(eeg_clip, (1, 0, 2))
        assert eeg_clip.shape[0] == num_sensors

        # (num_nodes, seq_len*input_dim)
        eeg_clip = eeg_clip.reshape((num_sensors, -1))

        sensor_id_to_ind = {}
        for i, sensor_id in enumerate(DODH_CHANNELS):
            sensor_id_to_ind[sensor_id] = i

        if swap_nodes is not None:
            for node_pair in swap_nodes:
                node_name0 = [
                    key for key,
                    val in sensor_id_to_ind.items() if val == node_pair[0]][0]
                node_name1 = [
                    key for key,
                    val in sensor_id_to_ind.items() if val == node_pair[1]][0]
                sensor_id_to_ind[node_name0] = node_pair[1]
                sensor_id_to_ind[node_name1] = node_pair[0]

        for i in range(0, num_sensors):
            for j in range(i + 1, num_sensors):
                xcorr = comp_xcorr(
                    eeg_clip[i, :], eeg_clip[j, :], mode='valid', normalize=True)
                adj_mat[i, j] = xcorr
                adj_mat[j, i] = xcorr

        adj_mat = abs(adj_mat)
        adj_mat = keep_topk(adj_mat, top_k=3, directed=True)

        return adj_mat

    def get(self, idx):
        preprocess = self.preprocess

        h5_file_name = self.records[idx]
        y = self.labels[idx]
        clip_idx = int(self.df_file.iloc[idx]["clip_index"])

        writeout_fn = h5_file_name.split(".h5")[0] + "_" + str(clip_idx)

        physical_len = int(self.freq * self.seq_len)
        start_idx = clip_idx * physical_len
        end_idx = start_idx + physical_len

        if self.preprocess=="no_pre" or self.preprocess=="time_freq":
            # read data
            try:
                signals, channels, _ = read_dreem_data(self.raw_data_path, h5_file_name)
            except:
                with h5py.File(os.path.join(self.raw_data_path, h5_file_name), "r") as hf:
                    signals = hf["signals"][:]
                    signals = np.transpose(
                        signals, (1, 0)
                    )  # (total_seq_len*freq, num_channels)
                    channels = hf["channels"][:]
                    channels = [ch.decode("UTF-8") for ch in channels]
                    fs = hf["fs"][()]
                    assert self.freq == fs
            channel_idxs = reorder_channels(channels, self.dataset_name)
            x = signals[channel_idxs, start_idx:end_idx]
            x = torch.FloatTensor(x).unsqueeze(-1)  # (num_channels, seq_len*freq, 1)
        else: 
            with h5py.File(os.path.join(self.raw_data_path, h5_file_name), "r") as hf:
                signals = hf["signals"][()]
                x = signals[:, start_idx:end_idx] 
            if self.preprocess=="fft":            
                x = torch.FloatTensor(x).unsqueeze(-1)  # (num_channels, seq_len*freq, 1)
            else:
                x = torch.FloatTensor(x)
        y = torch.LongTensor([y])

        if self.scaler is not None:
            # standardize
            x = self.scaler.transform(x)
        
        seq_len = torch.LongTensor([self.seq_len])
        adj_mat = self._get_indiv_graphs(np.array(x.permute(1,0,2)))

        supports = self._compute_supports(np.array(adj_mat))

        if preprocess == "time_freq":
            x_fft = list()
            x = np.array(x)
            # print(x[0,:,0].shape)
            for i in range(x.shape[0]):
                coff,freq = img_TimeFreq(x[i,:,0],250, 30, 'morl')
                x_fft.append(coff.transpose(0,1))
            x_fft = np.array(x_fft).transpose(0,2,1)
            x = torch.FloatTensor(x_fft)
        # elif preprocess == "reeg":
        #     x = np.array(x)
        #     # print(x[0,:,0].shape)
        #     F3db_lowpass = [4,8,13,30] #δ，θ，α，β，γ
        #     F3db_highpass = [0.5,4,8,13]
        #     reeg_list = list()
        #     for freq_idx in range(len(F3db_lowpass)):
        #         signal_preprocessed = list()
        #         for i in range(x.shape[0]):
        #             signal_filtered, inans = utils.filter_butterworth_withnans(x[i,:,0], 250, F3db_lowpass[freq_idx], F3db_highpass[freq_idx], 5)
        #             reeg = rEEG.gen_rEEG(signal_filtered,0,0.25,'rect',250,0,'reeg')
        #             signal_preprocessed.append(reeg)
        #         reeg_list.append(signal_preprocessed)
        #     x = np.array(reeg_list).transpose(1,2,0) #19*48*4 
        #     x = torch.FloatTensor(x)
        elif preprocess == "no_pre":
            x = np.array(x)
            signal_preprocessed = list()
            for i in range(x.shape[0]): #19*2400*1
                signal_filtered, inans = utils.filter_butterworth_withnans(x[i,:,0], 250, 30, 0.5, 5)
                signal_preprocessed.append(signal_filtered)
        #     if preprocess == "fft":
        #         x_fft, _ = computeFFT(np.array(signal_preprocessed), n=int(250 * self.seq_len))
        #         x = torch.FloatTensor(x_fft).unsqueeze(-1)
        #     else:
            x = torch.FloatTensor(np.array(signal_preprocessed)).unsqueeze(-1)

        # pyg graph
        data = Data(x=x.float(), y=y, seq_len=seq_len,supports=supports,writeout_fn=writeout_fn)

        return data


class Dreem_DataModule(pl.LightningDataModule):
    def __init__(
        self,
        raw_data_path,
        dataset_name,
        freq,
        train_batch_size,
        test_batch_size,
        num_workers,
        preprocess,
        standardize=True,
        balanced_sampling=False,
        use_class_weight=False,
        pin_memory=False,
    ):
        super().__init__()

        if use_class_weight and balanced_sampling:
            raise ValueError(
                "Choose only one of use_class_weight or balanced_sampling!"
            )

        self.raw_data_path = raw_data_path
        self.dataset_name = dataset_name
        self.train_batch_size = train_batch_size
        self.test_batch_size = test_batch_size
        self.num_workers = num_workers
        self.standardize = standardize
        self.balanced_sampling = balanced_sampling
        self.use_class_weight = use_class_weight
        self.pin_memory = pin_memory
        self.preprocess = preprocess
        self.num_nodes = len(DODH_CHANNELS)

        self.file_markers = {}
        for split in ["train", "val", "test"]:
            if dataset_name == "dodh":
                print("{}_file_markers.csv".format(split))
                self.file_markers[split] = pd.read_csv(
                    os.path.join(
                        DODH_FILEMARKER_DIR, "{}_file_markers.csv".format(split)
                    )
                )   
            else:
                raise NotImplementedError()
        if preprocess=="time_freq":
            standardize=False

        if standardize:
            train_files = list(set(self.file_markers["train"]["record_id"].tolist()))
            self.mean, self.std = self._compute_mean_std(
                train_files, num_nodes=self.num_nodes
            )
            print("mean:", self.mean.shape)

            self.scaler = StandardScaler(mean=self.mean, std=self.std)
        else:
            self.scaler = None

        self.train_dataset = DreemDataset(
            root=None,
            raw_data_path=self.raw_data_path,
            file_marker=self.file_markers["train"],
            split="train",
            dataset_name=dataset_name,
            freq=freq,
            preprocess=self.preprocess,
            scaler=self.scaler,
            transform=None,
            pre_transform=None,
        )

        # compute class weights
        if use_class_weight:
            self.class_weights = torch.FloatTensor(
                [
                    np.sum(self.train_dataset.labels == c) / len(self.train_dataset)
                    for c in np.arange(5)
                ]
            )
            self.class_weights /= torch.sum(self.class_weights)
            print("Class weight:", self.class_weights)
        else:
            self.class_weights = None

        self.val_dataset = DreemDataset(
            root=None,
            raw_data_path=self.raw_data_path,
            file_marker=self.file_markers["val"],
            split="val",
            dataset_name=dataset_name,
            freq=freq,
            preprocess=self.preprocess,
            scaler=self.scaler,
            transform=None,
            pre_transform=None,
        )

        self.test_dataset = DreemDataset(
            root=None,
            raw_data_path=self.raw_data_path,
            file_marker=self.file_markers["test"],
            split="test",
            preprocess=self.preprocess,
            dataset_name=dataset_name,
            freq=freq,
            scaler=self.scaler,
            transform=None,
            pre_transform=None,
        )

    def train_dataloader(self):

        if self.balanced_sampling:
            class_counts = list(
                Counter(self.train_dataset.get_labels().cpu().numpy()).values()
            )
            min_samples = np.min(np.array(class_counts))
            sampler = ImbalancedDatasetSampler(
                dataset=self.train_dataset,
                num_samples=min_samples * 5,
                replacement=False,
            )
            shuffle = False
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
    def _compute_mean_std(self, train_files, num_nodes=16):
        if self.preprocess == "no_pre":
            count = 0
            signal_sum = np.zeros((num_nodes))
            signal_sum_sqrt = np.zeros((num_nodes))
            print("Computing mean and std of training data...")
            for idx in tqdm(range(len(train_files))):
                try:
                    signal, channels, _ = read_dreem_data(
                        self.raw_data_path, train_files[idx]
                    )
                except:
                    with h5py.File(
                        os.path.join(self.raw_data_path, train_files[idx]), "r"
                    ) as hf:
                        signal = hf["signals"][:]
                        signal = np.transpose(
                            signal, (1, 0)
                        )  # (total_seq_len*freq, num_channels)
                        channels = hf["channels"][:]
                        channels = [ch.decode("UTF-8") for ch in channels]
                        fs = hf["fs"][()]
                channel_idxs = reorder_channels(channels, self.dataset_name)
                signal = signal[channel_idxs, :]
                signal_sum += signal.sum(axis=-1)
                signal_sum_sqrt += (signal**2).sum(axis=-1)
                count += signal.shape[-1]
            total_mean = signal_sum / count
            total_var = (signal_sum_sqrt / count) - (total_mean**2)
            total_std = np.sqrt(total_var)

            return np.expand_dims(np.expand_dims(total_mean, -1), -1), np.expand_dims(
                np.expand_dims(total_std, -1), -1
            )
        elif self.preprocess=="fft":
            count = 0
            signal_sum = np.zeros((num_nodes))
            signal_sum_sqrt = np.zeros((num_nodes))
            print("Computing mean and std of training data...")
            for idx in tqdm(range(len(train_files))):
                with h5py.File(os.path.join(self.raw_data_path, train_files[idx]), "r") as hf:
                    signal = hf["resampled_signal"][()]  # (num_nodes, time * freq)
                signal_sum += signal.sum(axis=-1)
                signal_sum_sqrt += (signal**2).sum(axis=-1)
                count += signal.shape[-1]
            total_mean = signal_sum / count
            total_var = (signal_sum_sqrt / count) - (total_mean**2)
            total_std = np.sqrt(total_var)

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
                        with h5py.File(os.path.join(self.raw_data_path, train_files[idx]), "r") as hf:
                            signal = hf["signals"][()]  # (num_nodes, time * freq)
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
            count = 0
            signal_sum = np.zeros((num_nodes))
            signal_sum_sqrt = np.zeros((num_nodes))
            print("Computing mean and std of training data...")
            for idx in tqdm(range(len(train_files))):
                with h5py.File(os.path.join(self.raw_data_path, train_files[idx]), "r") as hf:
                    signal = hf["resampled_signal"][()]  # (num_nodes, time * freq)
                signal_sum += signal.sum(axis=-1).sum(axis=-1)
                signal_sum_sqrt += (signal**2).sum(axis=-1).sum(axis=-1)
                count += signal.shape[-1]
            total_mean = signal_sum / count
            total_var = (signal_sum_sqrt / count) - (total_mean**2)
            total_std = np.sqrt(total_var)

            return np.expand_dims(np.expand_dims(total_mean, -1), -1), np.expand_dims(
                np.expand_dims(total_std, -1), -1
            )

    def teardown(self, stage=None):
        # clean up after fit or test
        # called on every process in DDP
        pass
