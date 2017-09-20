1. 问题：对每一个user,预测user对应的值类别l
2. 数据：每个user有一组基本特征（sex,age,cost,...）; 每个user有多次visit，每次visit都由多个item构成，user对应的类别为2分类
3. 拟解决方案：采用Recurrent Neural Network建模sequence数据抽取特征，然后关联二分类任务，端到端学习

具体解决步骤：
1) 将item看作单词，一次visit看作一个句子，然后使用word2vec映射为低维dense向量（原有item空间113，压缩dense向量纬度30-50-100）
2) 将user的基本特征看作特征向量，放入学习模型u_b
3) rnn模型建模这些visit,我采用基于gru核的单层rnn,其中每一个node的输出会连接一个attention weight学习机制,最终会weight-based sum每一个node的输出h获得最后的u_h
4) 针对基本特征u_b采用（W_b, b_b）针对rnn输出特征u_h采用(W_h, b_h)并联合sigmoid函数将两组结果映射为0~1的值域空间的向量u_B和u_H
5）concate这两个向量u_B和u_H，u = [u_B, u_H]
6) 再使用一组(W,b)， softmax(Wu+b)->y, 损失函数采用的cross_entropy
ax^{2} + by^{2} + c = 0