#导入程序运行必需的库
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
import os
import jieba
import itertools
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegressionCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

#读取索引文件，获取每封邮件的路径和标签，1代表垃圾，0代表正常
def get_label():
    mail_index=open(r'E:\AI\机器学习\model\补充内容\朴素贝叶斯\trec06c\full\index',"r",encoding="gb2312",errors="ignore")#参数 "r" 表示以只读模式打开文件,encoding="gb2312" 指定了文件的字符编码格式（适用于中文文本），而 errors="ignore" 参数则告诉 Python 忽略无法解码的字符，避免程序因为编码错误而崩溃
    index_list = [t for t in mail_index]
    index_split=[x.split() for x in index_list if len(x.split()) == 2]#将index_list中的元素按空格分割
    path_list = [y[1].replace('..', r'E:\AI\机器学习\model\补充内容\朴素贝叶斯\trec06c') for y in index_split]
    label_list = [1 if y[0]=="spam" else 0 for y in index_split]
    return  path_list, label_list


#提取邮件文本，去除邮件头部信息和不必要的信息
def get_Text(path):
    mail = open(path, "r", encoding="gb2312", errors='ignore')
    TextList = [text for text in mail]
    XindexList = [TextList.index(i) for i in TextList if re.match("[a-zA-Z0-9]", i)]
    text = ''.join(TextList[max(XindexList) + 1:])  # 去除邮件头
    text = re.sub('\s+', '', re.sub("\u3000", "", re.sub("\n", "", text)))  # 去空格分隔符及一些特殊字符
    return text


# 获取path、label列表
path_list, label_list = get_label()
# 获取所有文本
content_list = [get_Text(Path) for Path in path_list]

#加载中文停用词表，用于后续过滤掉无意义的词汇
with open(r'E:\AI\机器学习\model\补充内容\朴素贝叶斯\trec06c\stopwords.txt', encoding='utf8') as file:
    file_str = file.read()
    stopword_list = file_str.split('\n')

#分词和文本预处理，利用jieba对邮件内容进行分词，移除停用词，将所有分词结果组合成字符串列表
cutWords_list = []
startTime = time.time()

for mail in content_list:
    cutWords = [k for k in jieba.lcut(mail) if k not in set(stopword_list)]
    cutWords_list.append(cutWords)

print('jieba分词用时%.2f秒' % (time.time() - startTime))

content_text = [' '.join(text) for text in cutWords_list]

cv = CountVectorizer(max_features=5000, max_df=0.6, min_df=5)
counts = cv.fit_transform(content_text)
tfidf = TfidfTransformer()
tfidf_matrix = tfidf.fit_transform(counts)


def plot_confusion_matrix(cm, classes, title='Confusion matrix', cmap=plt.cm.Blues):
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=0)
    plt.yticks(tick_marks, classes)

    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, cm[i, j],
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')


train_X, test_X, train_y, test_y = train_test_split(tfidf_matrix, label_list, test_size=0.2, random_state=0)

mnb = MultinomialNB()
startTime = time.time()
mnb.fit(train_X, train_y)  # 训练过程
print('贝叶斯分类器训练用时%.2f秒' % (time.time() - startTime))

sc1 = mnb.score(test_X, test_y)  # 在测试集上计算得分
print('准确率为:', sc1)

y_pred1 = mnb.predict(test_X)
print('召回率为:', recall_score(test_y, y_pred1))
plot_confusion_matrix(confusion_matrix(test_y, y_pred1), [0, 1])
plt.show()

lr = LogisticRegressionCV(max_iter=10000)
startTime = time.time()
lr.fit(train_X, train_y)
print('逻辑回归分类器训练用时%.2f秒' % (time.time() - startTime))

sc2 = lr.score(test_X, test_y)
print('准确率为:', sc2)

y_pred2 = lr.predict(test_X)
print('召回率为:', recall_score(test_y, y_pred2))
plot_confusion_matrix(confusion_matrix(test_y, y_pred2), [0, 1])
plt.show()
