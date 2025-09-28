"""
Read original annotation files and export pairs of a EEG clip ID and its label into
a .txt file. Original EEG data are divided into clips by non-overlap windows.

seizure (label=1): seiz > 6 s
noseizure (label=0): bckg > 6 s, seiz < 0.01 s 

Authors: Yao Guo, Yonglin Wu
Date: 2023/12/7
"""

import sys
import os
import csv

print('----------------------------')
print('current path:',os.getcwd())
print('sys path: ', sys.path[0]) # sys.path是python的搜索模块的路径集
os.chdir(sys.path[0]) # 改变当前工作目录到指定的路径
sys.path.append("../")
print('current path:',os.getcwd())
print('----------------------------')

import pandas as pd
import numpy as np
# from args import get_args
import argparse

def getAllFiles(edfDir, event, txtDir, resampleDir, window_length, seiz_class):
    # print(event)

    # if event == 'seiz':
    #     label = "1"
    # elif event == 'bckg':
    #     label = "0"
    # else:
    #     print("No such event!!")
    #     return

    listFiles = os.listdir(edfDir)
    for i in range(0, len(listFiles)):
        path = os.path.join(edfDir, listFiles[i])
        # wakl around orginal data files util finds .csv_bi    
        if os.path.isdir(path): # is folder ?
            getAllFiles(path, event, txtDir, resampleDir, window_length, seiz_class) # Recursion       
        elif os.path.isfile(path): # is file ?
            if path.split(".")[1] == 'csv': # find .csv_bi
                # print(path)
                f = open(path)
                lines = f.readlines()
                n = 0 # num of events
                eventTime = np.array([0, 0]) # the start and end timing of each event
                for line in lines:
                    # print(line)
                    # duration of EEG data (s)
                    if line[2:10] == 'duration': 
                        duration = np.array(line.split(" ")[3:4], dtype='float')
                        durationRange = np.array(range(int(duration)))*0 # [0,...,0], len=duration
                    # find event annotations
                    if len(line.split(",")) > 4: # annotation e.g. 'TERM,1.0000,92.0822,seiz,1.0000'
                        str_name = line.split(",")[3]
                        
                        if str_name in event: # if is the target event
                            eventTime[0] = int(np.ceil(float(line.split(",")[1]))) # start timing of event
                            eventTime[1] = int(np.floor(float(line.split(",")[2]))) # end timing of event
                            durationRange[eventTime[0]:eventTime[1]] = durationRange[eventTime[0]:eventTime[1]] + 1 # durationRange during seizure becomes 1
                            n = n + 1
                
                # find event annotations
                if n > 0:
                    # print(n)
                    step = 2
                    # resize data into num_window * window_len
                    durationRange[np.where(durationRange > 1)[0]] = 1 # 可能有标注重叠，导致有的时刻大于1，重新修复成1
                    repairDurationRange = durationRange[:window_length * int(len(durationRange)/window_length)] # 保证为窗长的整数倍，去掉最后一个窗
                    ReReDuraRange = repairDurationRange.reshape((-1, window_length)) # 按照窗长 reshape
                    # ReReDuraRange = list()
                    # for index in range(int((len(durationRange)-window_length)/step+1)):
                    #     clip_duration = durationRange[index*step:index*step+window_length]
                    #     ReReDuraRange.append(clip_duration)
                    # ReReDuraRange = np.array(ReReDuraRange).reshape((-1, window_length)) 

                    # calculate seizure duration
                    SumRRDR = np.sum(ReReDuraRange, axis=1) # 计算每个窗中，有几秒是event(bckg/seiz)
                    
                    # check whether resample.h5 exist or not
                    h5Name = path.split('/')[-1].split('.csv')[0]
                    if os.path.exists(resampleDir+'/'+ h5Name + '.h5'):
                        # print(1)

                        # if event == 'seiz':
                        #     label = "1"
                            # seizures
                            # with open(txtDir+ 'sz.txt', "a+") as f: # 文件底部追加新内容
                        with open(txtDir, "a+") as f: # 文件底部追加新内容
                            for idxClipEvent in np.where(SumRRDR>6)[0]: # 一个clip中seiz持续时间超过6s，提取该clip的idx, idx从0开始
                                csv_write = csv.writer(f)
                                inputData = [h5Name + '.h5',str(idxClipEvent) , seiz_class] # label = 1
                                csv_write.writerow(inputData)
                                    # f.writelines(inputData)
                                    # f.writelines('\r\n')
                            # # no seizures
                            # # with open(txtDir+ 'nosz.txt', "a+") as f: # 文件底部追加新内容
                            #     for idxClipEvent in np.where(SumRRDR<0.01)[0]: # 一个clip中seiz持续事件为0s，提取该clip的idx, idx从0开始
                            #         csv_write = csv.writer(f)
                            #         inputData = [h5Name + '.h5',str(idxClipEvent) , '0'] # label = 1
                            #         csv_write.writerow(inputData)
                
                        # elif event == 'bckg':
                        #     label = 0
                        #     with open(txtDir + 'nosz.txt', "a+") as f: # 文件底部追加新内容
                        #         lines = f.readlines()
                        #         for idxClipEvent in np.where(SumRRDR>6)[0]: # 一个clip中event持续时间超过6s，提取该clip的idx, idx从0开始
                        #             inputData = h5Name + '.edf_' + str(idxClipEvent) + '.h5,' + label # label = 0
                        #             if inputData in lines:
                        #                 pass
                        #             else:
                        #                 f.writelines(inputData)
                        #                 f.writelines('\r\n')
                                    
                        # else:
                        #     print("No such event!")
                        #     return



def main(args):
    rootDir = args.raw_data_dir
    resampleDir = args.resampled_dir
    setType = ['train', 'dev', 'eval'] # type of data set
    window_length = [12] # length of clip windows (s)
    seizure_type = ['fnsz','gnsz','spsz','cpsz','absz','tnsz','tcsz']
    seizure_class = [0,3,0,0,2,1,1]
    for setT in setType:
        for WL in window_length:
            edfDir = rootDir + setT
            # txtDir = args.output_dir + setT + 'Set_seq2seq_'+ str(WL) + 's_'
            txtDir = args.output_dir + setT + '_file_markers_'+ str(WL) + 's.csv'
            if not (os.path.exists(txtDir)):
                # print(0)
            # if not (os.path.exists(txtDir+'sz.txt') or os.path.exists(txtDir+'nosz.txt')):
                for i in range(len(seizure_type)):
                    seiz = seizure_type[i]
                    seiz_class = seizure_class[i]
                    getAllFiles(edfDir=edfDir, event=seiz, txtDir=txtDir, resampleDir=resampleDir, window_length=WL, seiz_class = seiz_class)
            else:
                print("file exists!")
                return
    # for setT in setType:
    #     for WL in window_length:
    #         edfDir = rootDir + setT
    #         # txtDir = args.output_dir + setT + 'Set_seq2seq_'+ str(WL) + 's_'
    #         txtDir = args.output_dir + setT + '_file_markers_'+ str(WL) + 's.csv'
    #         getAllFiles(edfDir=edfDir, event='bckg', txtDir=txtDir, resampleDir=resampleDir, window_length=WL)

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw_data_dir",
        type=str,
        default='/home/lixinying/eeg_data/tusz/edf/',
        help="Directory to raw edf files.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default='/home/lixinying/ss/ss_model/data2/file_markers_tuh_v201_ss_class_nooverlap/',
        help="Output directory.")
    parser.add_argument(
        "--resampled_dir",
        type=str,
        default='/home/lixinying/data/resampled_tuh/',
        help="Directory to resampled signals.")
    args = parser.parse_args()

    main(args)
