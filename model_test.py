import torch
import torch.utils.data as Data  # torch中数据集处理的库
from torchvision import transforms  # transforms变形工具箱，数据集处理
from torchvision.datasets import ImageFolder  # 加载自定义数据集的库
from model import GoogLeNet, Inception
import time
from PIL import Image  # 读取图片


# 数据加载函数，导入测试数据
def test_data_process():
    ROOT_TRAIN = r"data\test"  # 定义数据集目录

    normalize = transforms.Normalize([0.162, 0.151, 0.138],[0.058, 0.052, 0.048])   # 计算出的均值和方差，几通道有几个
    test_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), normalize])  # 定义数据集处理方法变量：尺寸转换，格式转换   # 224 → 等比例缩放，短边=224，长边不定。  /   (224, 224) → 强制 224×224，比例可能失真。   ToTensor转格式已经进行了一次归一化了，但是..   normalize()是图片按照上述计算的方差和均值关系进行正态分布的归一化处理
                                                                                                   # transforms.Resize((224, 224))表示的传入的是tuple元组，transforms.Resize(224, 224) 表示传入的是两个位置参数
    test_data = ImageFolder(ROOT_TRAIN, transform=test_transform)  # 数据集加载


    test_dataloader = Data.DataLoader(dataset=test_data,
                                       batch_size=1,  # 测试的数据我们希望他是一张一张去测试，所以一张一批次
                                       shuffle=True,
                                       num_workers=0)  # 启用4个子进程并行加载数据，可以依据训练的机器修改

    return test_dataloader
# test_dataloader = test_data_process()   # 这一行可以当做一个小测试，测试代码是否有问题



# 测试函数
def test_model_process(model, test_dataloader):
    # 设定测试用到的设备，有GPU用GPU，没有就是CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # print(device)

    model = model.to(device)  # 将模型放入训练设备当中

    # 记录测试的时间
    since = time.time()

    # 初始化参数
    test_corrects = 0.0
    test_num = 0

    with torch.no_grad():  # 只进行前线传播，不进行参数计算。with是Python 上下文管理器关键字，用于进入运行时上下文，保证块内代码执行完毕后自动执行清理（退出）操作   torch.no_grad() 梯度关闭计算器（置0）：在测试过程中的前线传播节省显存、加速计算，确保不会误触梯度积累操作，常用于验证、测试或模型参数更新阶段
        for test_data_x, test_data_y in test_dataloader:  # 从test_dataloader这里获取的数据就是每次批次的数据
            test_data_x = test_data_x.to(device)  # 将特征放入设备中
            test_data_y = test_data_y.to(device)  # 将标签放入设备中

            model.eval()  # 设置为测试模式
            output = model(test_data_x)  # 前向传播过程，输入为测试数据集，输出为每个样本的预测值
            pre_lab = torch.argmax(output, dim=1)  # dim=1 表示“在这一行内方向找最大值”    dim=1 让 argmax 沿着列索引扫描，返回每行里得分最高的那列下标
            test_corrects += torch.sum(pre_lab == test_data_y.data)  # 预测正确，则准确度+1 。torch.sum布尔张量求和   .data把这个张量标签的数值拿出来
            test_num += test_data_x.size(0)  # 将所有的测试样本累加

    test_acc = test_corrects.double().item() / test_num  # 计算准确率
    print("测试的准确率为：", test_acc)
    time_use = time.time() - since
    print("测试耗费的时间{:0f}m{:0f}s".format(time_use // 60, time_use % 60))


# 上述测试数据已经处理完毕
# 下面开始测试
if __name__ == '__main__':
    model = GoogLeNet(Inception)  # 加载模型
    model.load_state_dict(torch.load("best model.pth"))  # 加载实例化模型

    test_dataloader = test_data_process()  # 加载测试数据
    # test_model_process(model, test_dataloader)  # 加载模型测试函数

    # # # # 设定测试用到的设备，有GPU用GPU，没有就是CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # # # print(device)
    # #                                                          #  总共十个类别，对应这0到9，模型输出的是对应十个类别的衣服概率值，取最大概率的那个，就等于模型预测到属于这个衣服  ??
    model = model.to(device)
    classes = ['cat', 'dog']
    # with torch.no_grad():
    #     for b_x, b_y in test_dataloader:
    #         b_x = b_x.to(device)
    #         b_y = b_y.to(device)
    #
    #         model.eval()  # 设置模型为验证模式
    #         output = model(b_x)
    #         pre_lab = torch.argmax(output, dim=1)  # dim=1 表示“在这一行内方向找最大值”    dim=1 让 argmax 沿着列索引扫描，返回每行里得分最高的那列下标
    #         result = pre_lab.item()  # .item()获取张量内的数值
    #         label = b_y.item()
    #
    #         print("预测值：", classes[result], "------" "真实值：", classes[label])


    image = Image.open("Qibao.jpg")   # 要进行归一化处理
    normalize = transforms.Normalize([0.162, 0.151, 0.138], [0.058, 0.052, 0.048])  # 计算出的均值和方差，几通道有几个
    test_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), normalize])
    image = test_transform(image)

    image = image.unsqueeze(0)  # 添加批次维度  PyTorch 模型只认 4 维输入（N,C,H,W），加这一维就是“造一个大小为 1 的批量”，让单张图也能通过 model(image)
    # print(image.shape)
    with torch.no_grad():
        model.eval()
        image = image.to(device)
        output = model(image)
        pre_lab = torch.argmax(output, dim=1)
        result = pre_lab.item()
    print("预测值：", classes[result])















