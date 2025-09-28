import os
import pandas as pd
import h5py
import numpy as np
import csv

FILEMARKER_DIR = '/home2/lixinying/graphs6/data2/file_markers_dodh/'
NEW_MARKER_DIR = "/home2/lixinying/graphs6/data2/file_markers_dodh_2stage/"

file_markers = {}
for split in ["train", "val", "test"]:
    file_markers[split] = pd.read_csv(
        os.path.join(
            FILEMARKER_DIR, "{}_file_markers.csv".format(split),
        )
    ) 

if not os.path.exists(NEW_MARKER_DIR):
    os.makedirs(NEW_MARKER_DIR)

for split in ["train","val","test"]:
    print(split)
    outputDir = os.path.join(NEW_MARKER_DIR, "{}_file_markers.csv".format(split))
    with open(outputDir, "a+") as f:
        csv_write = csv.writer(f)
        inputData = ["record_id","clip_index" , "label"] # label = 1
        csv_write.writerow(inputData)
    df_file = file_markers[split]
    record_id = df_file["record_id"].tolist()
    clip_index = df_file["clip_index"].tolist()
    label = df_file["label"].tolist()
    print(len(record_id))
    for idx in range(0,len(record_id)):
        if label[idx]==0:
            new_label=0
        # elif label[idx]==4:
        #     new_label=2
        else:
            new_label=1
        inputData = [record_id[idx],clip_index[idx] , new_label] # label = 1
        with open(outputDir, "a+") as f: 
            csv_write = csv.writer(f)
            csv_write.writerow(inputData)
    print(split+" Done!")

