import torch
from torch import nn
from torchsummary import summary

class Inception(nn.Module):  # 定义Inception块
    def __init__(self, in_channels, c1, c2, c3, c4):  # Inception一共有五个参数，第一个参数输入通道数大小，第二个参数 输出通道数大小
        super(Inception, self).__init__()  # 调用父类nn.Module的构造函数
        self.ReLU = nn.ReLU()

        self.p1_1 = nn.Conv2d(in_channels=in_channels, out_channels=c1, kernel_size=1)  # 路线1,1x1卷积

        self.p2_1 = nn.Conv2d(in_channels=in_channels, out_channels=c2[0], kernel_size=1)  # 路线2,1*1卷积层，3x3卷积层  c2 = （1x1卷积数， 3x3卷积数）
        self.p2_2 = nn.Conv2d(in_channels=c2[0], out_channels=c2[1], kernel_size=3, padding=1)

        self.p3_1 = nn.Conv2d(in_channels=in_channels, out_channels=c3[0], kernel_size=1)  # 路线3,1*1卷积层，5x5卷积层  c3 = （1x1卷积数， 5x5卷积数）
        self.p3_2 = nn.Conv2d(in_channels=c3[0], out_channels=c3[1], kernel_size=5, padding=2)

        self.p4_1 = nn.MaxPool2d(kernel_size=3, padding=1, stride=1)  # 路线4, 最大池化，1x1卷积  # 池化的默认参数是感受野的大小
        self.p4_2 = nn.Conv2d(in_channels=in_channels, out_channels=c4, kernel_size=1)

    def forward(self, x):
        p1 = self.ReLU(self.p1_1(x))    # self指当前对象自身，作用让方法内部能访问到这个对象自己的属性
        p2 = self.ReLU(self.p2_2(self.ReLU(self.p2_1(x))))  # 嵌套
        p3 = self.ReLU(self.p3_2(self.ReLU(self.p3_1(x))))  # 嵌套
        p4 = self.ReLU(self.p4_2(self.p4_1(x)))  # 一般池化层不跟激活函数



        return torch.cat((p1, p2, p3, p4), dim=1)  # 把四个特征图融合，多张图层叠起来，仅有通道数拼接   # dim=0 会把整个批次拼长；dim=2 会把高拼长；dim=3 会把宽拼长



class GoogLeNet(nn.Module):
    def __init__(self, Inception):
        super(GoogLeNet, self).__init__()

        self.b1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=64, kernel_size=7, stride=2, padding=3),   # 原FashionMNIST是单通道的数据，现在输入的猫狗大战图是3通道的
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.b2 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=192, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )    # b1 b2 前期准备就结束了

        self.b3 = nn.Sequential(
            Inception(192, 64, (96, 128), (16, 32), 32),  # 先1x1降维，在卷积，（96， 128）元组就是在按顺序告诉构造函数，  节省参数，保持灵活性
            Inception(256, 128, (128, 192), (32, 96), 64),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.b4 = nn.Sequential(
            Inception(480, 192, (96, 208), (16, 48), 64),  # 先1x1降维，在卷积，（96， 128）元组就是在按顺序告诉构造函数，  节省参数，保持灵活性
            Inception(512, 160, (112, 224), (24, 64), 64),
            Inception(512, 128, (128, 256), (24, 64), 64),
            Inception(512, 112, (128, 288), (32, 64), 64),
            Inception(528, 256, (160, 320), (32, 128), 128),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.b5 = nn.Sequential(
            Inception(832, 256, (160, 320), (32, 128), 128),  # 先1x1降维，在卷积，（96， 128）元组就是在按顺序告诉构造函数，  节省参数，保持灵活性
            Inception(832, 384, (192, 384), (48, 128), 128),
            nn.AdaptiveAvgPool2d((1, 1)),  # output_size 可以是一个 (H, W) 元组，也可以是一个数字（会被当成正方形）
            nn.Flatten(),
            nn.Linear(1024, 2)    # 这里输出 FashionMNIST是10分类， 现在猫狗大战是二分类
        )


        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias,0)

            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias,0)


    def forward(self, x):
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.b4(x)
        x = self.b5(x)
        return x  # 把最终的结果交回去，后面可以接loss函数或者softmax分类


if __name__ == '__main__':
    # 设定训练用到的设备，有GPU用GPU，没有就是CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # print(device)

    model = GoogLeNet(Inception).to(device)  # model:变量名，起个外号叫model ； 注意把Inception块放入到device里面

    print(summary(model, (3, 224, 224)))






































