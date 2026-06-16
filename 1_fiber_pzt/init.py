import numpy as np
from scipy.signal import medfilt
from scipy import signal
import scipy
from sklearn.model_selection import train_test_split
from collections import Counter
from scipy.signal import resample
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, recall_score, f1_score


l=[r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\concat\正常情况\id_1_data.npy",
r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\concat\液体泄漏\id_2_data.npy",
r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\concat\机械挖掘\id_3_data(400).npy",
r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\concat\机械挖掘\id_3_data(300).npy",
r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\concat\机械挖掘\id_3_data(200).npy",
r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\concat\人为干扰\id_4_data(100).npy"]

sample_frequency=2000# 更接近真实值
T=1/sample_frequency
