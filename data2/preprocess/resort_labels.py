import numpy as np
import pandas as pd
import csv

##重新整理csv文件
road = '/home2/lixinying/graphs6_unsupervised/data2/file_markers_tuh_v201_1/train_file_markers_12s.csv'
txtDir = '/home2/lixinying/graphs6_unsupervised/data2/file_markers_tuh_v201_new/train_file_markers_12s.csv'
h5_name = np.array(pd.read_csv(road, usecols=[0]))
h5_clip_index = np.array(pd.read_csv(road, usecols=[1]))
is_seizure = np.array(pd.read_csv(road, usecols=[2]))
h5_name_unique = np.unique(h5_name)
with open(txtDir, "a+", newline="") as f: # 文件底部追加新内容
    csv_write = csv.writer(f)
    inputData = ['file_name','clip_index','is_seizure']
    csv_write.writerow(inputData)
for h5_name_i in h5_name_unique:
    index = np.where(h5_name==h5_name_i)[0]
    h5_name_right = h5_name[index].squeeze(-1)
    h5_clip_index_right = h5_clip_index[index[np.argsort(h5_clip_index[index].squeeze())]].squeeze(-1)
    is_seizure_right = is_seizure[index[np.argsort(h5_clip_index[index].squeeze())]].squeeze(-1)
    with open(txtDir, "a+", newline="") as f: # 文件底部追加新内容
        for i in range(len(index)):
            csv_write = csv.writer(f)
            inputData = [h5_name_right[i] ,h5_clip_index_right[i] , is_seizure_right[i]]
            csv_write.writerow(inputData)