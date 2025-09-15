# DeepSeek-GRPO

首先我们回一下策略梯度算法
$$
\frac{1}{N} \sum^{N}_{n=1} \sum^{T_n}_{t=1} R(\tau^n) \nabla \log P_{\theta} (a^t_n|s^t_n)
$$
上面是策略梯度的公式，N代表N个轨迹trajectory，t代表setp，$T_n$代表第n个trajectory一共有$T_n$个setp，$R(\tau^n)$代表第n个trajectory得到的回报，$P_{\theta} (a^t_n|S^t_n)$代表在第n个trajectory，第t个状态s下，当前策略执行动作$a^t_n$的概率，策略梯度算法对策略的调整原则也很直观：

如果这个trajectory得到的回报是正的，就增加这个trajectory里所有状态下执行当时动作的概率，回报越大，增加的越多；

如果这个trajectory得到的回报是负的，就减少这个trajectory里所有状态下执行当时动作的概率，回报越小，减少的越多；

这里对于策略网络在给定一个状态下，执行当时动作概率进行调整的信号，就是以所在trajectory的整体回报作为指导信号的，但是这样对一个trajectory里所有步骤的动作都统一做调整，有点不太精确，因为一个动作不会影响它之前的reward，只会影响它执行之后的reward；另外一个动作是可以对它接下来的reward产生影响，但是有可能只影响接下来几步，而且影响会逐步衰减，后面的reward更多受它当时的动作影响。

所以这里就将整个trajectory的回报，改为对每一个动作之后的reward进行衰减累加：
$$
考虑动作影响时效\\
R^n_t=\sum{T_n}{t^`=t} \gamma^{t^`-t}r^{n}_{t^`}\\
\frac{1}{N} \sum^{N}_{n=1} \sum^{T_n}_{t=1} \textcolor{red}{R^n_t} \nabla \log P_{\theta} (a^t_n|s^t_n)
$$
通过这样的修改后，就能给调整每一个状态下执行当时动作更为精确的指导信号。

进一步，在一些坏的局势下做什么动作，都会得到负奖励，这个时候需要策略网络不是根据每个动作产生的回报的绝对值来调整，而是根据每个动作相比当前情况下其他动作的相对值来调整动作概率，所以引入了baseline，就是用当前动作的回报减去当前状态的期望回报，也就是baseline。
$$
考虑到动作的相对优势\\
\frac{1}{N} \sum^{N}_{n=1} \sum^{T_n}_{t=1} \textcolor{red}{(R^n_t-B(s^t_n))} \nabla \log P_{\theta} (a^t_n|s^t_n)
$$
接着引入了优势函数的概念：

$A_\theta =\textcolor{blue}{Q_\theta(s,a)}-\textcolor{red}{V_\theta(s)}$在state s下，做出action a，比其他动作能带来多少优势，是优势价值函数；

$\textcolor{blue}{Q_\theta(s,a)}$在state s下，做出action a，期望的回报，是动作价值函数；

$\textcolor{red}{V_\theta(s)}$在state s下，期望的回报，是状态价值函数；

用优势函数代替之前的回报，它就能为调整某一状态下执行当时动作的概率，提供最精确的指导信号
$$
\frac{1}{N} \sum^{N}_{n=1} \sum^{T_n}_{t=1} A_\theta(s^t_n,a^t_n) \nabla \log P_{\theta} (a^t_n|s^t_n)
$$
如果在一个状态下，不论是好的状态还是坏的状态，执行当时动作比其他动作优势大，那就提升在当时状态下执行当时动作的概率；反之就减少在当时状态下执行当时动作的概率。

可以看到优势函数可以为策略网络的学习提供准确的监督信号，但随之而来的问题是如何准确评估在某一状态下采取某一动作的优势，那就是使用之前PPO中说的GAE优势函数
$$
A_\theta (s_t,a)={Q_\theta(s,a)}-{V_\theta(s)}(1)\\
Q_\theta(s_t,a)=r_t+\gamma*V_\theta(s_{t+1})(2)\\
A_\theta(s_t,a)=r_t+\gamma*V_\theta(s_{t+1})-V_\theta(s_{t})(3)\\
V_\theta(s_{t+1})≈r_{t+1}+\gamma*V_\theta(s_{t+2})(4)\\
\\
A^1_\theta(s_t,a)=r_t+\gamma*V_\theta(s_{t+1})-V_\theta(s_{t})(5)\\
A^2_\theta(s_t,a)=r_t+\gamma*r_{t+1}+\gamma^2*V_\theta(s_{t+2})-V_\theta(s_{t})(5)\\
A^3_\theta(s_t,a)=r_t+\gamma*r_{t+1}+\gamma^2*r_{t+2}+\gamma^3*V_\theta(s_{t+3})-V_\theta(s_{t})(5)\\
A^4_\theta(s_t,a)=r_t+\gamma*r_{t+1}+\gamma^2*r_{t+2}+\gamma^3*r_{t+3}+...+\gamma^T*r_{T}-V_\theta(s_{t})(5)\\
\\
A^{GAE}_\theta (s_t,a)=\textcolor{blue}{(1-\lambda)} (A^1_\theta + \textcolor{blue}{\lambda}*A^2_\theta + \textcolor{blue}{\lambda}^2*A^3_\theta+...)(6)
$$
（1）优势价值函数等于动作价值函数减去状态价值函数

（2）动作价值函数可以表示为当前步的reward，加上衰减因子$\gamma$乘以下一步的状态价值函数

（3）将动作价值函数的表达式代入优势函数中，就可以看到优势函数中只有状态价值函数了，这样我们就只需要训练一个状态价值函数的网络，用来预测从一个状态到整个trajectory结束的获得的回报的期望，

（4）而每一个状态价值函数都约等于采样当前步的真实reward值，加上衰减因子乘以下一个状态的状态价值，

（5）这样可以一步采样、两步采样、三步采样来估算优势函数了，采样越少，大部分都是状态价值估计的值，越稳定，但是系统偏差大；采样越多，方差越大，

（6）而GAE优势函数就是给不同的采样步骤赋予不同的权重加权求和得到的，从而得到一个不错的优势估计

可以看到从最初原始的策略网络里，用整个trajectory的回报值作为调整某一状态下做出当时动作概率的指导信号，到后来考虑action之影响自己后面step的reward，并且会逐步衰减，再到后面考虑到每个action要减去当时状态的baseline，再到最后定义出优势函数。这些工作就是让对某个状态下做出当时动作的概率的指导信号越来越精确化。

现在回到大模型生成场景下的强化学习，看一下iGAE优势函数的计算，比如用户问了一个问题：

用户问题：什么是数据库？

大模型回答1：数据库是一个有组织的数据集合，允许高效的数据存储、检索和管理。

大模型回答2：数据库用于存储数据。

我们用训练好的reward模型给这两个回答不同的打分，reward只能对整个回答给出一个得分，而大模型是逐个生成token的，它以当前已经生成的序列作为当前状态，生成下一个token作为action，reward模型不能给每个action也就是每个token给出reward值，只能把回答作为一个整体给出一个打分，但是在训练状态价值网络时，是需要每一步的reward的，

![image-20250630140344975](./assets/image-20250630140344975.png)

之前在ppo代码中讲过，

![image-20250630141052692](./assets/image-20250630141052692.png)

reward模型给出的得分只放在最后一个token那里，其他token的得分为0，然后在此基础上加上当前训练模型和参考模型之前的kl散度乘以一个负值，这样就得到每个token对应的reward值了，很明显，最后一个token的reward的值是有意义的，其他token的reward的值只是用来限制新的模型不能和原来模型差别太大的kl散度，这些用kl散度生成的reward值是有一些作用，但是作用太过有限，reward的值最好是能直接评价这个动作对整个trajectory带来的是正面影响还是负面影响。比如在玩游戏时某一步吃到了金币，reward的值就为正，掉血了，reward的值就为负。但是在大模型生成时，我们都是以整体回答作为评判标准的，很难给每个token生成reward值，这里用kl散度实在是太牵强了。

回顾一下ppo算法中是怎么计算每个token的GAE优势值的

![image-20250630141320129](./assets/image-20250630141320129.png)

首先为每个token生成reward值，然后用这些reward值训练状态价值网络，最终利用每个token的reward的值和状态价值共同计算出GAE的值，不论是对状态价值网络的训练还是计算GAE的优势值，其基础监督信号都来自每个token的reward，而我们之前说过，我们给每个token的reward值并不准确，所以这里的状态价值网络和GAE的优势计算，都会变得并不准确。在大模型生成场景中我们只能对最终输出给出一个奖励值，而无法给其中每一步，也就是每一个token给出具有参考价值的奖励值，导致ppo在训练大模型时不是最优的。

GRPO是怎么解决这个问题的呢？

![image-20250630155702431](./assets/image-20250630155702431.png)

首先针对同一个prompt，通过采样生成多个不同的回答，然后调用reward模型或者基于规则的reward函数，只要能给出一个reward的值，表示这个回答的好坏即可。GRPO的思想是既然reward是针对整个回答的，无法给出每个token具有意义的reward的值，那就把一个回答序列看成一个整体，prompt是当前状态，那么一整个回答序列就是一个action，一个prompt下我们生成多个回答，就相当于在一个状态下采取了多个不同的action。

大模型回答问题的场景下，整个trajectory就只有一个状态和一个action，状态就是prompt序列，action就是输出序列，那么根据前面我们讲的优势函数的思想，怎么体现不同的回答也就是不同的action的优势呢？那就是每个回答得到的reward值减去所有回答得到的reward的值的均值，
$$
r_1=3.8\qquad r_2=5.2\qquad r_3=6.1\\
\widetilde{r_i}=\frac{r_i-mean(r)}{std(r)}\\
\widetilde{r_1}=-1.06 \qquad \widetilde{r_2}=0.14 \qquad \widetilde{r_3}=0.92
$$
同时为了在不同的prompt和回答之间的数据的一致性，在减去均值时同时除以这一组回答reward值的标准差，这样就得到了GRPO算法里每个回答的优势值，因为我们把整个回答所有的token都看作一个整体，就把这个优势值复制分配给每个token，这就是GRPO：group relative policy optimization，群体相对策略优化。

![image-20250630161007846](./assets/image-20250630161007846.png)

GRPO相比于PPO，它不用训练状态价值函数就可以直接得到优势值，简化了训练过程，并且这里的优势值在大模型场景下也更有意义，在PPO算法中的重要性采样函数：
$$
\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_\theta^{GAE}(s^t_n,a^t_n) \nabla\log {P_\theta(a^t_n\mid s^t_n)}\\
=\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_{\theta^`}^{GAE}(s^t_n,a^t_n) \frac{P_\theta(a^t_n|s^t_n)}{P_{\theta^`}(a^t_n|s^t_n)} \nabla\log {P_\theta(a^t_n\mid s^t_n)}\\
=\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_{\theta^`}^{GAE}(s^t_n,a^t_n) \frac{P_\theta(a^t_n|s^t_n)}{P_{\theta^`}(a^t_n|s^t_n)} \frac{\nabla P_\theta(a^t_n|s^t_n)}{P_{\theta}(a^t_n|s^t_n)}\\
=\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_{\theta^`}^{GAE}(s^t_n,a^t_n) \frac{\nabla P_\theta(a^t_n|s^t_n)}{P_{\theta^`}(a^t_n|s^t_n)}
$$
这里引入了一个老的策略网络$\theta^{`}$，然后就可以用老的策略网络采集的数据计算优势函数，用当前策略的概率/老的策略网络的概率，就可以重复利用数据，多次训练当前的策略网络。

最后对比一下PPO和GRPO的公式：

首先PPO的目标函数：就是让这个值尽可能大
$$
J_{ppo}=\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_{\theta^`}^{GAE}(s^t_n,a^t_n) \frac{\nabla P_\theta(a^t_n|s^t_n)}{P_{\theta^`}(a^t_n|s^t_n)}
$$
损失函数：有两种方式，一种是增加kl散度，一种是采用截断函数的方式
$$
Loss_{ppo}=-\frac{1}{N} \sum^{N}_{n=1} \sum^{T_n}_{t=1} A^{GAE}_{\theta^`}(s^{t}_{n},a^{t}_{n}) \frac {P_{\theta}(a^{t}_{n}|s^{t}_{n})} {P_{\theta^`}(a^{t}_{n}|s^{t}_{n})} + \beta KL( P_{\theta} , P_{\theta^`})\\
Loss_{ppo2}=-\frac{1}{N} \sum^{N}_{n=1} \sum^{T_n}_{t=1} \min ( \textcolor{red} {A^{GAE}_{\theta^`}(s^{t}_{n},a^{t}_{n}) \frac {P_{\theta}(a^{t}_{n}|s^{t}_{n})} {P_{\theta^`}(a^{t}_{n}|s^{t}_{n})}} , \textcolor{blue} {clip(\frac {P_{\theta}(a^{t}_{n}|s^{t}_{n})} {P_{\theta^`}(a^{t}_{n}|s^{t}_{n})} , 1-\epsilon ,1+\epsilon ) A^{GAE}_{\theta^`}(s^{t}_{n},a^{t}_{n})})
$$
为了和原始论文GRPO论文中的目标函数一致，这里GRPO的目标函数除了将优势函数替换为GRPO的优势函数外，同时应用了截断函数和kl散度，截断函数和kl散度都是为了约束当前训练的策略网络不能和参考网络差别太大，实际上只要一个就可以了，在transformer trl库中的GRPO trainer的实现中就只采用了kl散度，所以GRPO和PPO的目标函数的唯一区别是就是将PPO中的GAE优势函数替换成了GRPO的优势函数。GRPO的贡献就是提出了一个不需要训练状态价值网络就可以估算每个token优势值的方法，而且这个方法更加适合大模型生成强化学习场景
$$
J_{GRPO}=-\frac{1}{N} \sum^{N}_{n=1} \sum^{T_n}_{t=1} \min ( \textcolor{red} {A^{GRPO}_{\theta^`}(s^{t}_{n},a^{t}_{n}) \frac {P_{\theta}(a^{t}_{n}|s^{t}_{n})} {P_{\theta^`}(a^{t}_{n}|s^{t}_{n})}} , \textcolor{blue} {clip(\frac {P_{\theta}(a^{t}_{n}|s^{t}_{n})} {P_{\theta^`}(a^{t}_{n}|s^{t}_{n})} , 1-\epsilon ,1+\epsilon ) A^{GRPO}_{\theta^`}(s^{t}_{n},a^{t}_{n})})-\beta KL( P_{\theta} , P_{\theta^`})
$$
GRPOTrainer代码：

```python
def _prepare_inputs(self, inputs: dict[str,Union[torch.Tensor,Any]]) -> dict[str,Union[torch.Tensor,Any]]:
    # 计算一组reward的均值和标准差
    mean_grouped_rewards=rewards.view(-1, self.num_generations).mean(dim=1)
    std_grouped_rewards=rewards.view(-1, self.num_generations).std(dim=1)
    
    # Normalize the rewards to compute the advantages
    mean_grouped_rewards=mean_grouped_rewards.repeat_interleave(self.num_generations,dim=0)
    std_grouped_rewards=std_grouped_rewards.repeat_interleave(self.num_generations,dim=0)
    #用原始reward减去均值除以标准差，就得到每个回答相对于这一组回答的优势值
    advantages=(rewards-mean_grouped_rewards)/(std_grouped_rewards+1e-4)
    
```

```python
def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
    if return_outputs:
        raise ValueError("The GRPOTrainer does not support returning outputs")
    # compute the per-token log probabilities for the model
    
    prompt_ids, prompt_mask=inputs["prompt_ids"],inputs["prompt_mask"]
    completion_ids,completion_mask=inputs["completion_ids"],inputs["completion_mask"]
    input_ids=torch.cat([prompt_ids,completion_ids],dim=1)
    attention_mask=torch.cat([prompt_mask,completion_mask],dim=1)
    logits_to_keep=completion_ids.size(1)# we only need to compute the logits for the completion tokens
    
    per_token_logps=self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)
    
    # 计算当前训练网络与参考网络之间的kl散度
    ref_per_token_logps=inputs["ref_per_token_logps"]
    #当前策略网络和老的策略网络的概率值都是logprobability，所以这里exp两个logps的相减，就等于两个概率值相除
    per_token_kl=torch.exp(ref_per_token_logps-per_token_logps) - (ref_per_token_logps-per_token_logps)-1
    
    #计算重要性采样，因为GRPO训练的代码中，老的策略网络和当前策略网络是同一个，也就是每次采样数据只用来训练一次，所以这里可以看到重要性采样的分母部分本来应该是老的策略网络的概率值，但这里还是用的当前策略网络的概率值per_token_logps.detach()，需要注意的是，这里直接用当前策略网络概率值detach方法，返回一个不计算梯度的概率值来表示老的策略网络的概率值，后面将每个回答序列的一个优势值扩展维度给每个token
    # x - x.detach() allows for preserving gradients from x
    advantages=inputs["advantages"]
    per_token_loss=torch.exp(per_token_logps-per_token_logps.detach())*advantages.unsqueeze(1)
    # 增加kl散度部分，可以看到这里代码实现在loss函数中并没有截断函数部分，因为阶段函数和kl散度的作用是一样的
    per_token_loss=-(per_token_loss-self.beta*per_token_kl)
    loss=((per_token_loss*completion_mask).sum(dim=1)/completion_mask.sum(dim=1)).mean()
    
    #Log the metrics
    completion_length=self.accelerator.gather_for_metrics(completion_mask.sum(1)).float().mean().item()
    self._metrics["completion_length"].append(completion_length)
    
    mean_kl=((per_token_kl*completion_mask).sum(dim=1)/completion_mask.sum(dim=1)).mean()
    self._metrics["kl"].append(self.accelerator.gather_for_metrics(mean_kl).mean().item())
    return loss
```

