在深度学习项目中，数据处理是非常重要的一环，pytorch提供了两个类来帮助用户高效加载和处理数据：

dataset：负责数据的读取和预处理

dataloader：负责将数据分成小批量，支持多线程加速以及数据的打乱等等

我们以titanic数据集为例，看看如何使用pytorch中的dataset和dataloader类来处理数据

## 自定义dataset

dataset类提供了对数据集的抽象，任何自定义数据集都需要集成torch.utils.data.Dataset;

并实现两个方法：\_\_len\_\_和\_\_getitem\_\_(idx)，其中len方法需要返回整个数据集样本的个数，getitem需要能根据样本的index返回具体的样本；

一般情况下，对数据的预处理工作放在自定义的dataset类定义中。

我们看一下对于titanic数据集，要怎么实现一个自定义的dataset类：

```python
from torch.utils.data import Dataset
import pandas as pd
import torch

# 首先我们定义titanicDataset，它继承自Dataset类
class TitanicDataset(Dataset):
    # 在初始化方法中我们存储用户传入的文件路径
    def __init__(self,file_path):
        self.file_path=file_path
        # 定义每个字段的均值和标准差
        self.mean={
            "Pclass":2.236695,
            "Age":29.699118,
            "SibSp":0.512605,
            "Parch":0.431373,
            "Fare":34.694514,
            "Sex_female":0.365546,
            "Sex_male":0.634454,
            "Embarked_C":0.182073,
            "Embarked_Q":0.039216,
            "Embarked_S":0.775910
        }
        self.std={
            "Pclass":0.838250,
            "Age":14.526497,
            "SibSp":0.929783,
            "Parch":0.853289,
            "Fare":52.918930,
            "Sex_female":0.481921,
            "Sex_male":0.481921,
            "Embarked_C":0.386175,
            "Embarked_Q":0.194244,
            "Embarked_S":0.417274
        }
        # 通过loaddata方法加载数据
        self.data=self._load_data()
        self.feature_size=len(self.data.columns)-1
        
    
    def _load_data(self):
        # loaddata内部通过pandas读取数据
        df=pd.read_csv(self.file_path)
        # 删除不用的列
        df.df.drop(columns=["PassengerID","Name","Tickets","Cabin"])
        # 删除age有缺失的行
        df=df.dropna(subset=["Age"])
        # 进行onehot编码
        df=pd.get_dummies(df,columns=["Sex","Embarked"],dtype=int)
        # 进行数据的标准化
        base_features=["Pclass","Age","SibSp","Parch","Fare"]
        for i in range(len(base_features)):
            df[base_features[i]]=(df[base_features[i]]-self.mean[base_features[i]])/self.std[base_features[i]]
        return df
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self,idx):
        # 根据index返回训练用的数据，这里我们返回feature和label的tensor
        fetures=self.data.drop(columns=["Survived"]).iloc[idx].values
        label=self.data["Survived"].iloc[idx]
        return torch.tensor(fetures,dtype=torch.float32),torch.tensor(label,dtype=torch.float32)
```

## 自定义dataloader

一般情况下，我们不需要自定义dataloader，pytorch中默认实现的dataloader就可以满足我们的使用，它定义了如何批量读取数据的功能，比如你可以通过batchsize设置每次读取数据的大小，通过shuffle参数设置是否对数据集进行打乱，另外如果你的dataset的getitem比较费时，你可以通过num_workers参数指定多进程加载，比如这里的代码我们创建一个TitanicDataset，然后用dataloader来加载这个dataset，设置batchsize为32，shuffle为True，数据集会在每个迭代开始时，对数据集进行打乱，然后就可以通过for循环访问，每次访问dataloader，都会返回一个batch的inputs和labels

```python
from torch.utils.data import Dataloader

dataset=TitanicDataset(r"E:\data\titanic\train.csv")
dataloader=DataLoader(dataset,batch_size=32,shuffle=True)
for inputs,labels in dataloader:
    print(inputs.shape,labels.shape)
    break
#####################################
torch.Size([32,10]) torch.Size([32])
```

比如这里我们可以看到一个batch的input的形状为32*10，表明有32个样本，每个样本有10个feature，label的形状为32，分别对应32个样本的label值。