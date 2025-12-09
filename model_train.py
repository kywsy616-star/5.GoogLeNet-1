import copy
import time
import pandas as pd
import torch  # 把pytorch的主库拉进来，后面可以调用torch.xxx
from torchvision.datasets import ImageFolder  # 加载自定义数据集的库
from torchvision import transforms  # transforms变形工具箱，数据集处理
import numpy as np
import torch.utils.data as Data  # 数据加载与采样子模块 torch.utils.data别名Data，用于实现高效的数据集封装、批量采样、并行加载与迭代访问
import matplotlib.pyplot as plt
from model import GoogLeNet, Inception
# from torch import nn  注意和下面的功能无差异
import torch.nn as nn




# 数据加载函数
def train_val_data_process():

    ROOT_TRAIN = r"data\train"  # 定义数据集目录

    normalize = transforms.Normalize([0.162, 0.151, 0.138],[0.058, 0.052, 0.048])   # 计算出的均值和方差，几通道有几个
    train_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), normalize])  # 定义数据集处理方法变量：尺寸转换，格式转换   # 224 → 等比例缩放，短边=224，长边不定。  /   (224, 224) → 强制 224×224，比例可能失真。   ToTensor转格式已经进行了一次归一化了，但是..   normalize()是图片按照上述计算的方差和均值关系进行正态分布的归一化处理
                                                                                                   # transforms.Resize((224, 224))表示的传入的是tuple元组，transforms.Resize(224, 224) 表示传入的是两个位置参数
    train_data = ImageFolder(ROOT_TRAIN, transform=train_transform)  # 数据集加载



    train_data, val_data = Data.random_split(train_data, [round(0.8*len(train_data)), round(0.2*len(train_data))])

    train_dataloader = Data.DataLoader(dataset=train_data,
                                       batch_size=24,    # batch设置过小也可能出现不收敛的问题
                                       shuffle=True,  # 打乱
                                       num_workers=2)  # 启用4个子进程并行加载数据，可以依据训练的机器修改
    val_dataloader = Data.DataLoader(dataset=val_data,
                                     batch_size=24,
                                     shuffle=True,
                                     num_workers=2)
    return train_dataloader, val_dataloader


# 训练函数
def train_model_process(model, train_dataloader, val_dataloader, num_epochs):
    # 设定训练用到的设备，有GPU用GPU，没有就是CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # print(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # 使用Adam优化器 方便后续模型参数的更新，学习率设置为0.01
    criterion = nn.CrossEntropyLoss()  # 损失函数为交叉熵损失函数  # 分类当中一般使用交叉熵损失函数
    model = model.to(device)  # 将模型放入训练设备当中
    best_mmodel_wts = copy.deepcopy(model.state_dict())  # 复制当前模型参数  # 后面会把最优模型参数保存下来生成一个权重文件，在做测试时候可以加载


    # 初始化参数
    best_acc = 0.0  # 最高准确度
    train_loss_all = []  # 训练集损失列表
    val_loss_all = []  # 验证集损失列表
    train_acc_all = []  # 训练集准确度列表
    val_acc_all = []  # 验证集准确度列表

    # 记录每轮计算的时间
    since = time.time()

    for epoch in range(num_epochs):   # 一轮就是总的所有的数据
        print("epoch{}/{}".format(epoch, num_epochs-1))  # 例100轮次 0-99
        print("-"*10)  # 打印完一次就打印是个虚线（这里也就说明代码开始跑了开始训练了）

        # 初始化参数
        train_loss = 0.0
        train_corrects = 0.0
        val_loss = 0.0
        val_corrects = 0.0

        train_num = 0  # 训练集样本数量
        val_num = 0    # 验证集样本数量

        for step, (b_x, b_y) in enumerate(train_dataloader):  # 对每一个batch训练和计算，step 当前的batch序号  (b_x, b_y)这一批次的特征标签  enmuerate默认step从0开始
            b_x = b_x.to(device)  # 将特征放入训练设备
            b_y = b_y.to(device)  # 将标签放入训练设备
            model.train()  # 模型设置为训练模式

            output = model(b_x)  # 前向传播过程，输入为一个batch，输出为一个batch中对应的预测
            pre_lab = torch.argmax(output, dim=1)  # argmax取最大值的索引的函数； 查找每一行中最大的行标
            loss = criterion(output, b_y)  # 计算每一个batch的损失函数

            optimizer.zero_grad()  # 每一轮后都将梯度初始化为0，防止每一轮将梯度累计
            loss.backward()  # 反向传播计算
            optimizer.step()  # 根据反向传播的梯度信息来更新网络参数，以起到降低loss函数计算值的作用

            train_loss += loss.item() * b_x.size(0)  # 损失函数累加，方便后面做一些平均计算; 这里的loss是每个批次样本的平均损失函数； train_loss是50000个数据的所有的累加loss
            train_corrects += torch.sum(pre_lab == b_y.data)  # 预测正确准确度+1，然后全部的加起来
            train_num += b_x.size(0)  # 当前用于训练的样本总数量

        for step, (b_x, b_y) in enumerate(val_dataloader):  # 对每一个batch验证    验证本质是一个前向传播的过程
            b_x = b_x.to(device)  # 将特征放入验证设备
            b_y = b_y.to(device)  # 将标签放入验证设备
            model.eval()  # 模型设置为验证模式

            output = model(b_x)  # 前向传播过程，输入为一个batch，输出为一个batch中对应的预测
            pre_lab = torch.argmax(output, dim=1)  # argmax取最大值的索引的函数； 查找每一行中最大的行标
            loss = criterion(output, b_y)  # 计算每一个batch的损失函数

            val_loss += loss.item() * b_x.size(0)  # 损失函数累加，方便后面做一些平均计算
            val_corrects += torch.sum(pre_lab == b_y.data)  # 预测正确准确度+1，然后全部的加起来
            val_num += b_x.size(0)  # 当前用于验证的样本总数量

        # 下面的就是计算本轮次的loss和acc
        train_loss_all.append(train_loss / train_num)  # 计算并保存每一次迭代的loss值和准确率
        train_acc_all.append(train_corrects.double().item() / train_num)  # .item() 的作用是(张量变标量)：从一个只包含“单个值”的 PyTorch 张量（Tensor）中，把这个值“取”出来，变成一个纯粹的 Python 数字（scalar）。
        val_loss_all.append(val_loss / val_num)  # 计算并保存每一次迭代的loss值和准确率
        val_acc_all.append(val_corrects.double().item() / val_num)

        print("{} train loss:{:.4f} train acc: {:.4f}".format(epoch, train_loss_all[-1], train_acc_all[-1]))  # 这里：表示后面写的是格式的说明书， 4f表示浮点数，保留4位小数
        print("{} val loss:{:.4f} val acc: {:.4f}".format(epoch, val_loss_all[-1], val_acc_all[-1]))

        # 寻找最高准确度的权重参数
        if val_acc_all[-1] > best_acc:  # 寻找最高的准确度     -1 表示列表中的最后一个元素，也就是最新产生的一个验证准确率
            best_acc = val_acc_all[-1]  # 保存当前的最高准确度

            best_mmodel_wts = copy.deepcopy(model.state_dict())  # 保存当前的最高准确度，这里已经保存完了
        time_use = time.time() - since
        print("当前训练和验证耗费的时间{:0f}m{:0f}s".format(time_use//60, time_use%60))

    # 选择最优参数，for循环已经结束了，然后把最优的模型保存下来
    # torch.save(model.load_state_dict(best_mmodel_wts), "D:/py/1.Pytorch/例程/1.LeNet/best model.pth")  # 保存最优模型参数到这个地址  .pth是pytorch的独特的权重文件
    torch.save(best_mmodel_wts, "D:/py/1.Pytorch/例程/5.GoogLeNet-1/best model.pth")  # 保存最优模型参数到这个地址  .pth是pytorch的独特的权重文件  # best_mmodel_wts本身就是model.state_dict() 返回的字典
    # torch.save(model.state_dict(best_mmodel_wts), "D:/py/1.Pytorch/例程/1.LeNet/best model.pth") # 这个和上面一行的写法是正确的，其实也是冗余的

    train_process = pd.DataFrame(data={"epoch": range(num_epochs),  # pd.DataFrame 调用pandas库，新建一个二维表格（DataFrame）   data={}用字典的方式告诉DataFrame：列名  数据
                                       "train_loss_all": train_loss_all,
                                       "val_loss_all": val_loss_all,
                                       "train_acc_all": train_acc_all,
                                       "val_acc_all": val_acc_all})
    return train_process  # 之前train_process的缩进错了，应该是每一轮他有一个返回值

# 画图函数
def matplot_acc_loss(train_process):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)  # .subplot在画布上创建一个子图，1行两列，当前操作的是第1个位置（左边的格子）   plt.subplot(1, 2, 2)操作的就是右边的格子
    plt.plot(train_process["epoch"], train_process.train_loss_all, "ro-", label="train loss")  # plot画折线， train_process["epoch"],train_process.train_loss_all分别是X轴和Y轴，  "ro-"样式字符串：r红色，o实心圆点，-实线，  label=图例文字
    plt.plot(train_process["epoch"], train_process.val_loss_all, "bs-", label="val loss")
    plt.legend()  # 是 matplotlib 的“图例生成器 把前面所有 plt.plot(..., label="名称") 里的 label 收集起来,自动放在当前子图的合适位置
    plt.xlabel("epoch")
    plt.ylabel("loss")

    plt.subplot(1, 2, 2)  # .subplot在画布上创建一个子图，1行两列，当前操作的是第1个位置（左边的格子）   plt.subplot(1, 2, 2)操作的就是右边的格子
    plt.plot(train_process["epoch"], train_process.train_acc_all, "ro-", label="train acc")  # plot画折线， train_process["epoch"],train_process.train_loss_all分别是X轴和Y轴，  "ro-"样式字符串：r红色，o实心圆点，-实线，  label=图例文字
    plt.plot(train_process["epoch"], train_process.val_acc_all, "bs-", label="val acc")
    plt.legend()  # 是 matplotlib 的“图例生成器 把前面所有 plt.plot(..., label="名称") 里的 label 收集起来,自动放在当前子图的合适位置
    plt.xlabel("epoch")
    plt.ylabel("acc")

    plt.legend()
    plt.show()



# 上述数据已经全部准备好了
# 下面就可以进行训练了


if __name__ == '__main__':    # 被 python 运行时，先造模型 → 拿数据 → 训练 20 个 epoch → 把训练历史画出来
    AlexNet = GoogLeNet(Inception)  # 将模型实例化,后续训练使用  # 注意括号中和之前的代码的区别，GoogLeNet中要把Inception块输入进来
    train_dataloader, val_dataloader = train_val_data_process()  # 用train_dataloader, val_dataloader函数来保存train_val_data_process()的返回值
    train_process = train_model_process(AlexNet, train_dataloader, val_dataloader, 50)  # 跑训练的模型后的返回值给train_process
    matplot_acc_loss(train_process)  #调用自定义绘图函数，把刚才返回的 DataFrame 画成 loss/acc 曲线图

























