import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

# 用loadmat取出数据，因为这里是matlob的格式文档，所以用scipy库的loadmat方法取出，返回的是字典形式
data = loadmat('E:\AI\机器学习\model\data_sets\ex3data1.mat')

print(data['X'].shape,data['y'].shape)  # 看一下X和y俩列的维度
X = data['X']
y = data['y']

X = np.matrix(X)
y = np.matrix(y)
X_add1 = np.matrix(np.insert(data['X'], 0, values=np.ones(5000), axis=1))  # 在X的第一列加入1，方便和theta进行矩阵相乘
theta = np.matrix(np.zeros((401, 1)))


# 随机打印一个数字
def plot_one():
    any_num = np.random.randint(0, 5000)  # 随机取一个0-5000之内的一个数
    X_new = X[any_num].reshape(20, 20)  # 随机取出一行设其为一个20*20维度的矩阵
    print(f'这是：{y[any_num, :]}')  # 找出对应的数字
    fig, ax = plt.subplots(figsize=(2, 2))
    # 这里可以理解为一共有400个小方格，只有有值的方格才会被突出颜色，为零的都是背景，
    # 所以由于设置方阵的方法不同，数值的位置也会相应不同，数字会七扭八歪
    # 注意，这里数值高的部分会颜色深一些，相对数值低的颜色较浅，这也就是为什么有值的才会突出颜色
    ax.matshow(X_new, cmap='Blues')  # 这里matshow是展示出这个20*20的矩阵，数值为0的为空白，有值的为就方格图色
    plt.xticks([])  # 剔除x轴的刻度
    plt.yticks([])  # 剔除y轴的刻度
    plt.show()
#plot_one()


# 随机打印100个数字
def plot_hundred():
    any_hudwords = np.random.choice(range(0, 5000), 100)  # 因为要取100个数字所以用np.random.choice,返回的是ndarray数组类型
    # X[]的意思是默认取any_hudwords所选取的100行
    X_new = X[any_hudwords]
    # y[]也同理
    y_new = y[any_hudwords]
    # 这里nrows和ncols分别代表了行和列，也就是含有10*10一百个子图，控制这些子图的方式就是ax，取第一个子图那就是ax[0][1]
    fig, ax = plt.subplots(figsize=(8,8), nrows=10, ncols=10, sharex=True, sharey=True)
    for i in range(10):
        for k in range(10):
            # 下面代表的是每个子图都进行填充，X_new从第一行取到lues第100行，每行400个数据初始化为20*20的方阵，颜色设置为Blues
            ax[i][k].matshow(X_new[i * 10 + k].reshape(20, 20), cmap='Blues')
    print(y_new.reshape(1, 100))  # 将选取的100个数据所对应的数值用1*100的维度输出（便于观察）
    plt.xticks([])  # 剔除x轴的刻度
    plt.yticks([])  # 剔除y轴的刻度
    plt.show()
#plot_hundred()


# 假设函数（也是边界线判断）
def sigmod(z):
    return 1 / (1 + np.exp(-z))


# 代价函数
def cost_fuc(X_add1, y, theta, lamda):
    first = -(np.multiply(np.log(sigmod(X_add1 @ theta)), y).sum())  # 第一项
    second = -(np.multiply(np.log(1 - sigmod(X_add1 @ theta)), (1 - y)).sum())  # 第二项
    regular = (lamda / (2 * len(X))) * np.power(theta, 2).sum()  # 正则一项
    return (first + second) / len(X) + regular

# 梯度下降函数
def gradient_fuc(X_add1, y, theta, lamda, update_times):
    for i in range(update_times):
        reg_theta = (lamda / len(X_add1)) * theta
        reg_theta[0] = 0  # 不惩罚theta0
        theta = theta - (1 / len(X_add1) * (X_add1.T @ (sigmod(X_add1 @ theta) - y)))  # 第一项求导为1
        theta = theta + reg_theta
    return theta



# 一对多问题，
def one_vs_all(theta, X_add1, y, lamda, update_times):
    theta_sum = np.matrix(np.zeros((10, 401)))  # 将各个theta的总矩阵设置成 10*401 维度
    for i in range(1, 11):  # 1-10，一共十个分类，循环十次，每循环一次都是 1vs其他
        y_classify = []  # 设置一个y在循环当中的替换容器，这里存放着本次要判断的结果
        for k in y:
            if k == i:
                y_classify.append(1)  # 命中为 1
            else:
                y_classify.append(0)  # 未命中为 0
        y_classify = np.array(y_classify).reshape(5000, 1)  # 将此替代器进行塑性，提高维度，1维度列表变为5000*1的矩阵
        theta_i = gradient_fuc(X_add1, y_classify, theta, lamda, update_times)  # 梯度下降函数得出每次的theta的矩阵
        theta_sum[i - 1] = theta_i.T  # 这里因为我们得到的是401 * 1的theta矩阵，所以需要重新塑性为1*401放入总的theta矩阵的每一行中（10*401）
    print(theta_sum)
    return theta_sum



# 预测函数
def predict_fuc(theta_sum, X_add1, y):
    p_matrix = sigmod(X_add1 @ theta_sum.T)  # 总的概率矩阵，维度为（5000*10），每一列的名字都可以当作是预测数值，注意从0开始
    p_max = np.argmax(p_matrix, axis=1)  # 搜索每一行的最大值并返回其下标，一共5000行，返回5000个预测的最大概率的下标
    p_max = np.matrix(p_max.reshape(5000, 1) + 1)  # 将其重塑为一个5000 * 1维度的矩阵，并所有值加一，因为默认矩阵是从0开始的
    print(p_max, p_max.shape)
    count = 0  # 计数器
    for i in range(0, 5000):
        if p_max[i] == y[i]:
            count = count + 1
    return count / len(y)



theta_sum = one_vs_all(theta, X_add1, y, 0.01, 10000)
print(f'预测率为：{predict_fuc(theta_sum, X_add1, y)}')