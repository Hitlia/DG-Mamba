import os
import pandas as pd
import h5py
import numpy as np
from EEG_feature.src.NEURAL_py_EEG import rEEG, utils

FILEMARKER_DIR = '/home/lixinying/mamba_gcn/data2/file_markers_dodh/'
RAW_DATA_DIR = "/home/lixinying/data/h5/dodh/"
H5_DATA_DIR = "/data/lixinying/dodh_reeg_5fb/"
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

if not os.path.exists(H5_DATA_DIR):
    os.makedirs(H5_DATA_DIR)
F3db_lowpass = [4,8,13,30,50] #δ，θ，α，β，γ
F3db_highpass = [0.5,4,8,13,30]
# F3db_lowpass = [30]
# F3db_highpass = [0.5]
Fs = 250
for split in ["train","val","test"]:
    print(split)
    df_file = file_markers[split]
    records = list(set(df_file["record_id"].tolist())) 
    print(len(records))
    for idx in range(0,len(records)):
        h5_file_name = records[idx]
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
        # print(signals.shape)
        channel_idxs = reorder_channels(channels, "dodh")
        # print(channel_idxs)

        signals = signals[channel_idxs, :] 
        reeg_list = list()
        for freq_idx in range(len(F3db_lowpass)):
            signal_preprocessed = list()
            for i in range(signals.shape[0]):
                signal_filtered, inans = utils.filter_butterworth_withnans(signals[i,:], Fs, F3db_lowpass[freq_idx], F3db_highpass[freq_idx], 5)
                # print(signal_filtered.shape)
                reeg = rEEG.gen_rEEG(signal_filtered,0,0.5,'rect',Fs,0,'reeg')
                # print(reeg.shape)
                signal_preprocessed.append(reeg)
                # print(len(signal_preprocessed))
            # print(np.array(signal_preprocessed).shape)
            reeg_list.append(signal_preprocessed)
        # print(np.array(reeg_list).transpose(1,2,0).shape)
        save_dir = os.path.join(H5_DATA_DIR,h5_file_name)
        with h5py.File(save_dir, 'w') as hf: hf.create_dataset('signals', data=np.array(reeg_list).transpose(1,2,0))
    print(split+" Done!")

