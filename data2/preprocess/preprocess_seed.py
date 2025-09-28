import numpy as np
import scipy.io as sio
import csv
import h5py
import os
from EEG_feature.src.NEURAL_py_EEG import rEEG, utils


root_path = '/data/lixinying/seed/SEED/Preprocessed_EEG/'
data_save_path = '/data/lixinying/seed/seed_h5_19ch/'
reeg_save_path = '/data/lixinying/seed/seed_reeg_8hz_5fb_50/'
FILEMARKER_DIR = '/home/lixinying/mamba_gcn/data2/file_markers_seed_60s/'

def channel_process(data,channel_1,channel_2):
    data_processed = list()
    for i in range(len(channel_1)):
        data_processed.append(data[channel_1[i]]-data[channel_2[i]])
    return np.array(data_processed)

if not os.path.exists(data_save_path):
    os.makedirs(data_save_path)

if not os.path.exists(reeg_save_path):
    os.makedirs(reeg_save_path)

if not os.path.exists(FILEMARKER_DIR):
    os.makedirs(FILEMARKER_DIR)
    
label_path = root_path + 'label.mat'
label_file = sio.loadmat(label_path)
labels = np.array(label_file['label'][0])
labels[np.where(labels==-1)]=2

train_set = [1,3,4,6,9,11,12,14,15]
val_set = [2,7,10]
test_set = [5,8,13]

seq_len = 60
sampling_rate = 200
F3db_lowpass = [4,8,13,30,50] #δ，θ，α，β，γ
F3db_highpass = [0.5,4,8,13,30]
EEG_CHANNELS = [
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",
    "FP2-F8",
    "F8-T8",
    "T8-P8",
    "P8-O2",
    "FZ-CZ",
    "CZ-PZ",
]

TUH_CHANNELS = [
    "EEG FP1",
    "EEG FP2",
    "EEG F3",
    "EEG F4",
    "EEG C3",
    "EEG C4",
    "EEG P3",
    "EEG P4",
    "EEG O1",
    "EEG O2",
    "EEG F7",
    "EEG F8",
    "EEG T3",
    "EEG T4",
    "EEG T5",
    "EEG T6",
    "EEG FZ",
    "EEG CZ",
    "EEG PZ",
]
channel_idx = [0,2,7,11,25,29,41,47,58,60,5,13,23,31,41,49,9,27,45]
channel_1 = [0,5,23,41,0,7,25,43,2,11,29,47,2,13,31,49,9,27]
channel_2 = [5,23,41,58,7,25,43,58,11,29,47,60,13,31,49,60,27,45]


# subjects = np.arange(1,16).tolist()
# train_files = list()
# val_files = list()
# test_files = list()
# for subject in subjects:
#     temp = list()
#     for xpath, dirnanme, fnames in os.walk(root_path):
#         for f in fnames:
#             if f.startswith(str(subject)+'_'):
#                 temp.append(f)
#     train_files.append(temp[0])
#     val_files.append(temp[1])
#     test_files.append(temp[2])
# for split in ["train","val","test"]:
#     marker_file_dir = os.path.join(FILEMARKER_DIR, "{}_file_markers.csv".format(split))
#     if not os.path.exists(marker_file_dir):
#         with open(marker_file_dir,'a+') as f:
#             writer = csv.writer(f)
#             header = ['record_id','clip_index','label']
#             writer.writerow(header)

#     if split == 'train':
#         files = train_files
#     elif split == 'val':
#         files = val_files
#     else:
#         files = test_files
#     for file in files:
#         file_name = root_path + file
#         data_file = sio.loadmat(file_name)
#         keys = list(data_file.keys())
#         for i in range(15):
#             data = data_file[keys[i+3]]
#             h5_file_name = file.split('.mat')[0]+'_'+str(i+1)+'.h5'
#             label = labels[i]
#             for clip_index in range(int(data.shape[1]//(seq_len*sampling_rate))):
#                 data_row = [h5_file_name,str(clip_index),str(label)]
#                 with open(marker_file_dir,'a+') as f:
#                     writer = csv.writer(f)
#                     writer.writerow(data_row)
            
#     print(split+" Done!")


for split in ["train","val","test"]:
    marker_file_dir = os.path.join(FILEMARKER_DIR, "{}_file_markers.csv".format(split))
    if not os.path.exists(marker_file_dir):
        with open(marker_file_dir,'a+') as f:
            writer = csv.writer(f)
            header = ['record_id','clip_index','label']
            writer.writerow(header)

    if split == 'train':
        subjects = train_set
    elif split == 'val':
        subjects = val_set
    else:
        subjects = test_set
    files = list()
    for subject in subjects:
        for xpath, dirnanme, fnames in os.walk(root_path):
            for f in fnames:
                if f.startswith(str(subject)+'_'):
                    files.append(f)
    for file in files:
        file_name = root_path + file
        data_file = sio.loadmat(file_name)
        keys = list(data_file.keys())
        for i in range(15):
            data = data_file[keys[i+3]]
            # data = channel_process(data,channel_1,channel_2)
            # data = data[channel_idx,:]
            h5_file_name = file.split('.mat')[0]+'_'+str(i+1)+'.h5'
            label = labels[i]
            for clip_index in range(int(data.shape[1]//(seq_len*sampling_rate))):
                data_row = [h5_file_name,str(clip_index),str(label)]
                with open(marker_file_dir,'a+') as f:
                    writer = csv.writer(f)
                    writer.writerow(data_row)
            # save_dir = os.path.join(data_save_path,h5_file_name)
            # with h5py.File(save_dir, 'w') as hf: hf.create_dataset('signals', data=np.array(data))
            
            # reeg_list = list()
            # for freq_idx in range(len(F3db_lowpass)):
            #     signal_preprocessed = list()
            #     for i in range(data.shape[0]):
            #         signal_filtered, inans = utils.filter_butterworth_withnans(data[i,:], sampling_rate, F3db_lowpass[freq_idx], F3db_highpass[freq_idx], 5)
            #         reeg = rEEG.gen_rEEG(signal_filtered,0,1/8,'rect',sampling_rate,0,'reeg')
            #         signal_preprocessed.append(reeg)
            #     reeg_list.append(signal_preprocessed)
            # reeg_save_dir = os.path.join(reeg_save_path,h5_file_name)
            # with h5py.File(reeg_save_dir, 'w') as hf: hf.create_dataset('signals', data=np.array(reeg_list).transpose(1,2,0))
    print(split+" Done!")