import torch
# 首先定义一个batch norm的input
bn_input=torch.rand((2,3,4,4))
# 定义我们自己的batch norm的方法，
def batch_norm(x:torch.Tensor,eps=1e-05)->torch.Tensor:
    # 首先定义alpha和beta两个可以学习的参数，shape取的都是tensor的第二个维度，也就是3，3个不同的通道
    alpha=torch.nn.Parameter(torch.ones(x.shape[1]))
    beta=torch.nn.Parameter(torch.ones(x.shape[1]))
    # 计算均值和方差，可以看到均值和方差都是对batchsize，图片的宽和图片的高来进行求解的，也就是说我们消灭了batchsize，图片的宽和图片的高的维度，对所有channel编号相同的数值进行计算均值和标准差
    # 最后得到的结果是每一个channel都有一个均值和方差，
    mean=torch.mean(x,dim=(0,2,3),keepdim=True)
    var=torch.var(x,dim=(0,2,3),keepdim=True,unbiased=False)
    # 计算标准的normalization，
    output=(x-mean)/torch.sqrt(var+eps)
    # 对normalization进行仿射变换，就得到了我们最终的batch norm的输出
    output=output-alpha.view(1,-1,1,1)+beta.view(1,-1,1,1)
    return output
# 定义pytorch里面的BatchNorm2d
bn=torch.nn.BatchNorm2d(3)
# 比较我们定义的batch norm和pytorch中的batch norm输出结果是否一致
print("Torch BN output:\n",bn(bn_input))
print("Our BN output:\n",batch_norm(bn_input))