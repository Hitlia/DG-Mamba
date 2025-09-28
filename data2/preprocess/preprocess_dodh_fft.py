import os
import pandas as pd
import h5py
import numpy as np
from scipy.fftpack import fft
import pywt
from EEG_feature.src.NEURAL_py_EEG import utils

FILEMARKER_DIR = '/home/lixinying/mamba_gcn/data2/file_markers_dodh_3stage/'
RAW_DATA_DIR = "/home/lixinying/data/h5/dodh/"
H5_DATA_DIR_fft = "/home/lixinying/data/dodh_fft/"
H5_DATA_DIR_tf = "/home/lixinying/data/dodh_timeFreq/"
DODH_CHANNELS = [
    "C3_M2",
    "F3_F4",
    "F3_M2",
    "F3_O1",
    "F4_M1",
    "F4_O2",
    "FP1_F3",
    "FP1_M2",
    "FP1_O1",
    "FP2_F4",
    "FP2_M1",
    "FP2_O2",
    "ECG",
    "EMG",
    "EOG1",
    "EOG2",
]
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

def read_dreem_data(data_dir, file_name):
    with h5py.File(os.path.join(data_dir, file_name), "r") as f:
        labels = f["hypnogram"][()]

        signals = []
        channels = []
        for key in f["signals"].keys():
            for ch in f["signals"][key].keys():
                signals.append(f["signals"][key][ch][()])
                channels.append(ch)
    signals = np.stack(signals, axis=0)

    return signals, channels, labels

file_markers = {}
seq_len = 30
for split in ["train","val", "test"]:
    file_markers[split] = pd.read_csv(
        os.path.join(
            FILEMARKER_DIR, "{}_file_markers.csv".format(split),
        )
    ) 

if not os.path.exists(H5_DATA_DIR_fft):
    os.makedirs(H5_DATA_DIR_fft)
if not os.path.exists(H5_DATA_DIR_tf):
    os.makedirs(H5_DATA_DIR_tf)

F3db_lowpass = 30
F3db_highpass = 0.5
Fs = 250
seq_len=30
for split in ["train","val","test"]:
    print(split)
    df_file = file_markers[split]
    records = list(set(df_file["record_id"].tolist())) 
    print(len(records))
    for idx in range(0,len(records)):
        h5_file_name = records[idx]
        if not os.path.exists(os.path.join(H5_DATA_DIR_tf,h5_file_name)):
            print(h5_file_name)
            try:
                signals, channels, _ = read_dreem_data(RAW_DATA_DIR, h5_file_name)
            except:
                with h5py.File(os.path.join(RAW_DATA_DIR, h5_file_name), "r") as hf:
                    signals = hf["signals"][:]
                    signals = np.transpose(
                        signals, (1, 0)
                    )  # (total_seq_len*freq, num_channels)
                    channels = hf["channels"][:]
                    channels = [ch.decode("UTF-8") for ch in channels]
                    fs = hf["fs"][()]
                    assert Fs == fs
            channel_idxs = reorder_channels(channels, "dodh")
            signals = signals[channel_idxs, :] 

            signal_filtered = signals
            # print(signals.shape)
            for i in range(signals.shape[0]):
                signal_filtered[i,:], inans = utils.filter_butterworth_withnans(signals[i,:], Fs, F3db_lowpass, F3db_highpass, 5)
            signal_filtered = np.array(signal_filtered)
            # print(signal_filtered.shape)
            num_channals,time_length = signal_filtered.shape
            window_len = Fs*seq_len
            clip_index = np.arange(0,int(time_length/window_len))
            for clip in clip_index:
                time_start_idx = clip*window_len
                time_end_idx = time_start_idx + window_len
                signal = signal_filtered[:,time_start_idx:time_end_idx,]
                x_tf = list()
                for i in range(signal.shape[0]):
                    coff,freq = img_TimeFreq(signal[i,:],Fs, 30, 'morl')
                    x_tf.append(coff.transpose(0,1))
                x_tf = np.array(x_tf).transpose(0,2,1)
                signal_preprocessed, _ = computeFFT(np.array(signal), n=window_len)
                if clip==0:
                    x_tf_all = np.array(x_tf)
                    x_fft_all = np.array(signal_preprocessed)
                else:
                    x_tf_all = np.concatenate([x_tf_all,x_tf],axis=1)
                    x_fft_all = np.concatenate([x_fft_all,signal_preprocessed],axis=1)
            # print(x_tf_all.shape)
            # print(x_fft_all.shape)
            save_dir_fft = os.path.join(H5_DATA_DIR_fft,h5_file_name)
            with h5py.File(save_dir_fft, 'w') as hf: hf.create_dataset('signals', data=np.array(x_fft_all))
            save_dir_tf = os.path.join(H5_DATA_DIR_tf,h5_file_name)
            with h5py.File(save_dir_tf, 'w') as hf: hf.create_dataset('signals', data=np.array(x_tf_all))
    print(split+" Done!")
