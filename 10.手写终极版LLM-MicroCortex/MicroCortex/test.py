import torch


# 首先我们需要改造以下我们定义的模型
class MyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # 定义一个量化占位符
        self.quant = torch.ao.quantization.QuantStub()
        self.linear1 = torch.nn.Linear(3, 3, bias=False)
        self.relu = torch.nn.ReLU()
        self.linear2 = torch.nn.Linear(3, 1, bias=False)
        # 定义一个反量化占位符
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, inputs):
        # 在forward函数中需要量化的部分，前后分别调用量化和反量化
        q_inputs = self.quant(inputs)
        outputs = self.linear1(q_inputs)
        outputs = self.relu(outputs)
        outputs = self.linear2(outputs)
        f_outputs = self.dequant(outputs)
        return f_outputs
"""
可以看到我们定义了量化和反量化的占位符，在forward函数中，模型输入和模型输出前分别调用了量化和反量化，
"""

# 构造训练数据
weights = torch.tensor([[1.1], [2.2], [3.3]])

torch.manual_seed(123)
training_features = torch.randn(12000, 3)
training_labels = training_features @ weights

# 构造测试数据
torch.manual_seed(123)
test_features = torch.randn(1000, 3)
test_labels = test_features @ weights

# 写一个简单的训练循环，迭代100次训练这个网络
model = MyModel()

# 量化感知训练的准备
model.qconfig=torch.ao.quantization.get_default_qconfig('x86')
model_prepared=torch.ao.quantization.prepare_qat(model)

optimizer = torch.optim.Adam(model_prepared.parameters(), lr=0.1)
# 训练这个量化感知模型
for i in range(100):
    preds = model_prepared(training_features)
    loss = torch.nn.functional.mse_loss(preds, training_labels)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

# 测试这个量化感知模型，输出它在测试集上的mse的值
model_prepared.eval()
with torch.no_grad():
    preds = model_prepared(test_features)
    mse = torch.nn.functional.mse_loss(preds, test_labels)
    print(f"float32 model testing loss:{mse.item():.3f}")

# 转换量化感知模型为Int8模型
model_int8=torch.ao.quantization.convert(model_prepared)

# 测试量化后的模型，输出它在测试集上的mse的值
with torch.no_grad():
    preds = model_int8(test_features)
    mse = torch.nn.functional.mse_loss(preds, test_labels)
    print(f"int8 model testing loss:{mse.item():.3f}")

# 打印原始模型里linear1的weight的值，是float32的
print("float32 model linear1 parameters:\n", model_prepared.linear1.weight)
# 打印量化后模型linear1的weight的值，是int8的
print("int8 model linear1 parameters(int8):\n", torch.int_repr(model_int8.linear1.weight()))
# 打印量化后模型在反量化后linear1的weight的值，是float32的
print("int8 model linear1 parameters:\n", model_int8.linear1.weight())