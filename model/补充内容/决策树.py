# 导入所需的库
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 导入 sklearn 中的工具
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 导入鸢尾花数据集
iris = load_iris()
X = iris.data  # 特征矩阵
y = iris.target  # 类别向量
feature_names = iris.feature_names  # 特征名称
class_names = iris.target_names  # 类别名称

# 查看数据集的基本信息
print("特征矩阵的形状：", X.shape)
print("类别向量的形状：", y.shape)
print("特征名称：", feature_names)
print("类别名称：", class_names)

# 将数据集划分为训练集和测试集，比例为 7:3
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 查看训练集和测试集的大小
print("训练集的大小：", X_train.shape[0])
print("测试集的大小：", X_test.shape[0])


# 定义决策树节点类
class Node:
    def __init__(self, feature=None, value=None, label=None, left=None, right=None):
        self.feature = feature  # 节点的划分特征的索引
        self.value = value  # 节点的划分特征的值
        self.label = label  # 节点的类别标签
        self.left = left  # 节点的左子树
        self.right = right  # 节点的右子树


# 定义决策树类
class Tree:
    def __init__(self, max_depth=None, min_samples_split=2):
        self.root = None  # 树的根节点
        self.max_depth = max_depth  # 树的最大深度
        self.min_samples_split = min_samples_split  # 树的最小分裂样本数


# 定义计算信息熵的函数
def entropy(y):
    n = len(y)  # 数据集大小
    labels_count = {}  # 统计不同类别出现的次数
    for label in y:
        if label not in labels_count:
            labels_count[label] = 0
        labels_count[label] += 1

    ent = 0.0  # 初始化信息熵
    for label in labels_count:
        p = labels_count[label] / n  # 计算每个类别出现的概率
        ent -= p * np.log2(p)  # 累加信息熵

    return ent


# 定义计算信息增益的函数
def info_gain(X, y, feature, value):
    n = len(y)  # 数据集大小

    # 根据特征和值划分数据
    X_left = X[X[:, feature] <= value]  # 左子集，特征值小于等于划分值的样本
    y_left = y[X[:, feature] <= value]  # 左子集对应的类别
    X_right = X[X[:, feature] > value]  # 右子集，特征值大于划分值的样本
    y_right = y[X[:, feature] > value]  # 右子集对应的类别

    # 计算划分前后的信息熵和信息增益
    ent_before = entropy(y)  # 划分前的信息熵
    ent_left = entropy(y_left)  # 左子集的信息熵
    ent_right = entropy(y_right)  # 右子集的信息熵
    ent_after = len(y_left) / n * ent_left + len(y_right) / n * ent_right  # 划分后的信息熵，加权平均
    gain = ent_before - ent_after  # 信息增益

    return gain


# 定义生成决策树的函数
def build_tree(X, y, depth=0):
    # 如果满足终止条件，则返回一个叶子节点
    if len(X) == 0 or depth == max_depth or len(np.unique(y)) == 1 or np.all(X == X[0]) or len(X) < min_samples_split:
        label = np.argmax(np.bincount(y))  # 当前数据集中最多的类别
        return Node(label=label)  # 返回一个叶子节点

    # 否则，选择最佳的划分特征和值
    best_gain = 0.0  # 初始化最大信息增益
    best_feature = None  # 初始化最佳划分特征
    best_value = None  # 初始化最佳划分值

    # 遍历所有特征
    for feature in range(X.shape[1]):
        # 遍历所有可能的划分值，这里我们使用特征的中位数作为候选值
        value = np.median(X[:, feature])
        # 计算当前特征和值的信息增益
        gain = info_gain(X, y, feature, value)
        # 如果当前信息增益大于最大信息增益，则更新最佳划分特征和值
        if gain > best_gain:
            best_gain = gain
            best_feature = feature
            best_value = value

    # 根据最佳划分特征和值，划分数据集为左右两个子集
    X_left = X[X[:, best_feature] <= best_value]  # 左子集，特征值小于等于划分值的样本
    y_left = y[X[:, best_feature] <= best_value]  # 左子集对应的类别
    X_right = X[X[:, best_feature] > best_value]  # 右子集，特征值大于划分值的样本
    y_right = y[X[:, best_feature] > best_value]  # 右子集对应的类别

    # 递归地生成左右两个子树
    left = build_tree(X_left, y_left, depth + 1)  # 左子树，深度加一
    right = build_tree(X_right, y_right, depth + 1)  # 右子树，深度加一

    # 返回一个非叶子节点，其划分特征和值为最佳划分特征和值，其左右子树为生成的左右子树
    return Node(feature=best_feature, value=best_value, left=left, right=right)


# 创建一个决策树对象
tree = Tree(max_depth=3)  # 设置最大深度为 3

# 用训练数据生成决策树，并将其赋给根节点属性
tree.root = build_tree(X_train, y_train)


# 定义预测新数据的函数
def predict(x, node):
    # 如果当前节点是叶子节点，则返回其类别标签
    if node.feature is None:
        return node.label

    # 否则，根据当前节点的划分特征和值，将新样本划分到左右两个子树中的一个，并递归地在该子树上进行预测
    if x[node.feature] <= node.value:  # 如果新样本在当前节点划分特征上的取值小于等于划分值，则进入左子树
        return predict(x, node.left)  # 在左子树上进行预测，并返回结果
    else:  # 如果新样本在当前节点划分特征上的取值大于划分值，则进入右子树
        return predict(x, node.right)  # 在右子树上进行预测，并返回结果


# 创建一个空的列表，用于存储预测结果
y_pred = []

# 遍历测试数据，对每个样本进行预测，并将结果添加到列表中
for x in X_test:
    y_pred.append(predict(x, tree.root))

# 将列表转换为 numpy 数组，方便计算
y_pred = np.array(y_pred)

# 计算并打印预测的准确率
acc = accuracy_score(y_test, y_pred)
print("预测的准确率为：", acc)