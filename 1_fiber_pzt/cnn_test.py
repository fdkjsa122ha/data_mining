from cnn_net import ComplexCNNSignalClassifier
from init import *
from cnn import x_test,y_test
import torch
from sklearn.metrics import accuracy_score, recall_score, f1_score

model = ComplexCNNSignalClassifier(2000, 6)
state_dict = torch.load(r'v2/model.pth')
model.load_state_dict(state_dict)

# 转换测试集数据并调整形状
x_test, y_test = torch.tensor(x_test, dtype=torch.float32).unsqueeze(1), torch.tensor(y_test, dtype=torch.long)
print(x_test.size(),y_test.size())

# 预测测试集
model.eval()  # 切换到评估模式
with torch.no_grad():  # 不需要计算梯度
    y_pred = model(x_test)  # 获取预测结果

# 获取预测类别
_, predicted = torch.max(y_pred, 1)

# 将预测结果和真实标签转换为 NumPy 数组
y_true = y_test.numpy()  # y_test 是原始标签
y_pred = predicted.numpy()

# 计算准确率
accuracy = accuracy_score(y_true, y_pred)

# 计算召回率（对每个类别计算）
recall = recall_score(y_true, y_pred, average='macro')  # average='macro' 对所有类别进行平均

# 计算 F1 分数（对每个类别计算）
f1 = f1_score(y_true, y_pred, average='macro')

# 输出各项指标
print(f"Accuracy: {accuracy:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")