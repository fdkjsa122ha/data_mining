from init import *
from cnn_net import ComplexCNNSignalClassifier
from convert_to_feature import augment_signal


input_size = 2000  # 信号的长度
num_classes = 6  

# 实例化模型
model = ComplexCNNSignalClassifier(input_size=input_size, num_classes=num_classes)

data_size=2000
signal_data=[]
signal_label=[]
aug_signal_data=[]
aug_signal_label=[]

for i in range(len(l)):
    data=np.load(l[i])
    for j in range(int(len(data)/data_size)):
        signal_data.append(data[j*data_size:(j+1)*data_size])
        signal_label.append(i)
        for sig in augment_signal(data[j*data_size:(j+1)*data_size]):
            aug_signal_data.append(sig)
            aug_signal_label.append(i)
x_train,x_test,y_train,y_test=train_test_split(signal_data,signal_label,test_size=0.5,random_state=42,stratify=signal_label)
X=np.append(x_train,aug_signal_data,axis=0)
y=np.append(y_train,aug_signal_label,axis=0)
X=torch.tensor(X,dtype=torch.float32).unsqueeze(1)
y=torch.tensor(y,dtype=torch.long)
print(X.size(),y.size())
dataset = TensorDataset(X,y)
train_loader = DataLoader(dataset, batch_size=128, shuffle=True)
def train():
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=3e-5)

    # 训练模型
    num_epochs = 23
    for epoch in range(num_epochs):
        model.train()  # 设定模型为训练模式
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            # 前向传播
            outputs = model(inputs)
            
            # 计算损失
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # 统计准确率
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = correct / total * 100
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%")

    torch.save(model.state_dict(), 'model.pth')