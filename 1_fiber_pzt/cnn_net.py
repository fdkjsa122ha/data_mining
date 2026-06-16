from init import *
class ComplexCNNSignalClassifier(nn.Module):
    def __init__(self, input_size, num_classes):
        super(ComplexCNNSignalClassifier, self).__init__()

        # 卷积层1
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=5, stride=1, padding=2)
        self.bn1 = nn.BatchNorm1d(32)  # 批标准化
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        
        # 卷积层2
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2)
        self.bn2 = nn.BatchNorm1d(64)  # 批标准化
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        # 卷积层3
        self.conv3 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=5, stride=1, padding=2)
        self.bn3 = nn.BatchNorm1d(128)  # 批标准化
        self.pool3 = nn.AvgPool1d(kernel_size=2, stride=2)  # 使用平均池化

        # 残差连接部分
        self.res_conv1 = nn.Conv1d(32, 64, kernel_size=1, stride=1)  # 为残差连接调整维度
        self.res_conv2 = nn.Conv1d(64, 128, kernel_size=1, stride=1)  # 为残差连接调整维度

        # 全连接层1
        self.fc1 = nn.Linear(128 * 250, 512)
        self.fc2 = nn.Linear(512, num_classes)

        # Dropout 层
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        # 卷积层1 + 批标准化 + 激活 + 池化
        x1 = self.pool1(torch.relu(self.bn1(self.conv1(x))))

        # 卷积层2 + 批标准化 + 激活 + 池化
        x2 = self.pool2(torch.relu(self.bn2(self.conv2(x1))))

        # 卷积层3 + 批标准化 + 激活 + 池化
        x3 = self.pool3(torch.relu(self.bn3(self.conv3(x2))))

        # 残差连接
        x_res1 = self.res_conv1(x1)
        x_res2 = self.res_conv2(x2)

        # 使残差连接的维度匹配
        x_res2 = x_res2[:, :, :x3.size(2)]  # 截取匹配的大小

        # 残差连接将特征加到当前层
        x3 += x_res2

        # 扁平化
        x3 = x3.view(x3.size(0), -1)  # 扁平化成一维

        # 全连接层1 + Dropout
        x = torch.relu(self.fc1(x3))
        x = self.dropout(x)  # 防止过拟合

        # 全连接层2
        x = self.fc2(x)
        
        return x