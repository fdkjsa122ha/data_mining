import numpy as np

data1=np.load(r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\origin\100\realtime_data_10098_rate_2000_pzt_100.0_20260414_214640.npy")
data2=np.load(r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\origin\100\realtime_data_10098_rate_2000_pzt_100.0_20260414_214836.npy")
data=np.concatenate([data1,data2])
np.save(r"F:\1_project_store\2_dev_info\3_data_set\7_sensor_signal\concat\正常传输\id_4_data(100).npy",data)

