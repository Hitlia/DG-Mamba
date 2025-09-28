import os
import pandas as pd
import h5py
import numpy as np
from scipy.fftpack import fft
from EEG_feature.src.NEURAL_py_EEG import utils
import pywt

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

FILEMARKER_DIR = '/home/lixinying/mamba_gcn/data2/file_markers_tuh_v201_new/'
RAW_DATA_DIR = "/home/lixinying/data/resampled_tuh/"
H5_DATA_DIR_fft = "/home/lixinying/data/tuh_fft/"
H5_DATA_DIR_timeFreq = "/home/lixinying/data/tuh_timeFreq/"

file_markers = {}
seq_len = 12
for split in ["train", "val", "test"]:
    file_markers[split] = pd.read_csv(
        os.path.join(
            FILEMARKER_DIR, "{}_file_markers_{}s.csv".format(split, seq_len),
        )
    ) 

if not os.path.exists(H5_DATA_DIR_fft):
    os.makedirs(H5_DATA_DIR_fft)
if not os.path.exists(H5_DATA_DIR_timeFreq):
    os.makedirs(H5_DATA_DIR_timeFreq)
F3db_lowpass = 30
F3db_highpass = 0.5
Fs = 200
for split in ["train","val","test"]:
    print(split)
    df_file = file_markers[split]
    records = list(set(df_file["file_name"].tolist())) 
    print(len(records))
    for idx in range(0,len(records)):
        h5_file_name = records[idx]
        with h5py.File(os.path.join(RAW_DATA_DIR, h5_file_name), "r") as hf:
            signals = hf["resampled_signal"][()] # (num_nodes, time * freq) 
        
        signal_filtered = signals
        for i in range(signals.shape[0]):
            signal_filtered[i,:], inans = utils.filter_butterworth_withnans(signals[i,:], Fs, F3db_lowpass, F3db_highpass, 5)
        signal_filtered = np.array(signal_filtered)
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
        save_dir_fft = os.path.join(H5_DATA_DIR_fft,h5_file_name)
        with h5py.File(save_dir_fft, 'w') as hf: hf.create_dataset('resampled_signal', data=np.array(x_fft_all))
        save_dir_tf = os.path.join(H5_DATA_DIR_timeFreq,h5_file_name)
        with h5py.File(save_dir_tf, 'w') as hf: hf.create_dataset('resampled_signal', data=np.array(x_tf_all))
    print(split+" Done!")

