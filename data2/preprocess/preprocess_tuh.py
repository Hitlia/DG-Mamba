import os
import pandas as pd
import h5py
import numpy as np
from EEG_feature.src.NEURAL_py_EEG import rEEG, utils

FILEMARKER_DIR = '/home/lixinying/ss/ss_model/data2/file_markers_tuh_v201_ss_class_nooverlap/'
RAW_DATA_DIR = "/home/lixinying/data/resampled_tuh/"
H5_DATA_DIR = "/data/lixinying/tuh_reeg_8hz_4class/"

file_markers = {}
seq_len = 12
for split in ["train", "val", "test"]:
    file_markers[split] = pd.read_csv(
        os.path.join(
            FILEMARKER_DIR, "{}_file_markers_{}s.csv".format(split, seq_len),
        )
    ) 

if not os.path.exists(H5_DATA_DIR):
    os.makedirs(H5_DATA_DIR)
F3db_lowpass = [4,8,13,30] #δ，θ，α，β，γ
F3db_highpass = [0.5,4,8,13]
# F3db_lowpass = [30]
# F3db_highpass = [0.5]
Fs = 200
for split in ["train","val","test"]:
    print(split)
    df_file = file_markers[split]
    records = list(set(df_file["file_name"].tolist())) 
    print(len(records))
    for idx in range(0,len(records)):
        h5_file_name = records[idx]
        if h5_file_name == "aaaaajrs_s001_t000.h5":
            print(h5_file_name)
        # with h5py.File(os.path.join(RAW_DATA_DIR, h5_file_name), "r") as hf:
        #     signals = hf["resampled_signal"][()] # (num_nodes, time * freq) 
        # reeg_list = list()
        # for freq_idx in range(len(F3db_lowpass)):
        #     signal_preprocessed = list()
        #     for i in range(signals.shape[0]):
        #         signal_filtered, inans = utils.filter_butterworth_withnans(signals[i,:], Fs, F3db_lowpass[freq_idx], F3db_highpass[freq_idx], 5)
        #         # print(signal_filtered.shape)
        #         reeg = rEEG.gen_rEEG(signal_filtered,0,1/8,'rect',Fs,0,'reeg')
        #         # print(reeg.shape)
        #         signal_preprocessed.append(reeg)
        #         # print(len(signal_preprocessed))
        #     # print(np.array(signal_preprocessed).shape)
        #     reeg_list.append(signal_preprocessed)
        # # print(np.array(reeg_list).transpose(1,2,0).shape)
        # save_dir = os.path.join(H5_DATA_DIR,h5_file_name)
        # with h5py.File(save_dir, 'w') as hf: hf.create_dataset('resampled_signal', data=np.array(reeg_list).transpose(1,2,0))
    print(split+" Done!")
    