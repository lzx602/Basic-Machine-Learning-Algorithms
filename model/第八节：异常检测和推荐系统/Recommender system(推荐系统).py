import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.optimize import minimize

data = loadmat('E:\AI\机器学习\model\data_sets\ex8_movies.mat')
print(data.keys())
Y = data['Y']   # 不用用户对于不同电影的评分，行为电影数，列为用户数
R = data['R']   # 判断是否有评分，维度与Y矩阵相同
print(Y.shape, R.shape)


data2 = loadmat('E:\AI\机器学习\model\data_sets\ex8_movieParams.mat')
print(data2.keys())
X = data2['X']   # 电影的特征，行为电影数，列为特征数
Theta = data2['Theta']   # 用户的特征，行为用户数，列为特征数
num_users = int(data2['num_users'])  # 用户数量
num_movies = int(data2['num_movies'])  # 电影数量
num_features = int(data2['num_features'])  # 特征数量(X和Theta矩阵的)

