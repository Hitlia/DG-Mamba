import sys
# from constants2 import TUH_CHANNELS, TUH_FREQUENCY
from eeg_data_utils import (
    resampleData,
    getEDFsignals,
    getOrderedChannels,
)
from tqdm import tqdm
import argparse
import numpy as np
import os
import pyedflib
import h5py
import scipy

TUH_FREQUENCY = 200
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

def resample_all(raw_edf_dir, save_dir):
    edf_files = []
    for path, subdirs, files in os.walk(raw_edf_dir):
        for name in files:
            # print(name)
            if ".edf" in name:
                edf_files.append(os.path.join(path, name))

    failed_files = []
    for idx in tqdm(range(len(edf_files))):
        edf_fn = edf_files[idx]

        save_fn = os.path.join(save_dir, edf_fn.split("/")[-1].split(".edf")[0] + ".h5")
        if os.path.exists(save_fn):
            print("{} exists. Skipping...".format(save_fn))
            continue
        try:
            f = pyedflib.EdfReader(edf_fn)

            orderedChannels = getOrderedChannels(
                edf_fn, False, f.getSignalLabels(), TUH_CHANNELS
            )
            signals = getEDFsignals(f)
            signal_array = np.array(signals[orderedChannels, :])
            sample_freq = f.getSampleFrequency(0)
            if sample_freq != TUH_FREQUENCY:
                signal_array = resampleData(
                    signal_array,
                    to_freq=TUH_FREQUENCY,
                    window_size=int(signal_array.shape[1] / sample_freq),
                )

            with h5py.File(save_fn, "w") as hf:
                # print(save_fn)
                hf.create_dataset("resampled_signal", data=signal_array)
                hf.create_dataset("resample_freq", data=TUH_FREQUENCY)
        except BaseException:
            failed_files.append(edf_fn)

    print("DONE. {} files failed.".format(len(failed_files)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Resample.")
    parser.add_argument(
        "--raw_edf_dir",
        type=str,
        default='/home/lixinying/eeg_data/tusz/edf/',
        help="Full path to raw edf files.",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default='/home/lixinying/data/resampled_tuh/',
        help="Full path to dir to save resampled signals.",
    )
    args = parser.parse_args()

    resample_all(args.raw_edf_dir, args.save_dir)
