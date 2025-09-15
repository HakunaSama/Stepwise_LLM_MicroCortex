## 强化学习算法ppo原理

### 几个强化学习的概念：

Agent、Reward、Action、Observation、State、Environment

我们以推箱子游戏举例子，假如我们现在有一个训练好的智能体可以自己玩推箱子游戏

agent：训练好的智能体

reward：已经归置的箱子的个数

action：移动的方向

obaservation、state都是箱子和玩家的当前位置、墙壁位置、目标位置等等关键信息

enviroment：就是游戏本身

ActionScope：可选择的动作，比如上、下、左、右

Policy：策略函数，输入当前state，输出action的概率分布。就是一个模型

```
Π(left|st)=0.1
Π(up|st)=0.3
Π(right|st)=0.7
```

Trajectory：轨迹，一连串状态和动作的序列{s0,a0,s1,a1,...}，一定是从开始到结束才能被称为一条Trajectory，对于大模型而言，就是一次完整的问答。

return：回报，从当前时间点到游戏结束的reward的累计和

期望的计算公式是：每个可能结果的概率与结果值的乘积之和

目标：训练一个Policy神经网络，在所有状态s下，给出相应的action，能使得到的return期望最大，或者说在所有Trajectory中得到的return的期望最大

如果一个Trajectory的return是大于0的，那么就增加这个trajectory链路里所有状态下采取对应action的概率，这样就增加了这个Trajectory整体的概率，如果一个trajectory的return是小于0的，那么就减小这个trajectory链路里所有状态下采取对应action的概率。这样就减少了这个Trajectory整体的概率

如果x分布服从p(x)，我们想要求f(x)的期望，期望公式为对于每一个可能的x，求f(x)*p(x)，然后累加

首先计算所有Trajectory的期望
$$
E(R(\tau))_{\tau \sim P_{\theta}(\tau)}=\sum_{t}R(\tau)P_{\theta}(\tau)
$$
该公式含义是对于服从$P_{\theta}(\tau)$分布的所有Trajectory，我们对所有的可能Trajectory的概率和Reward相乘累加求和就是整体的期望。

由于我们只能改变神经网络的参数而不能改变环境的reward，所以我们对 $\theta$ 求梯度

所有Trajectory的期望对于 $\theta$ 的梯度等于所有当前Trajectory概率对于theta的梯度乘以reward值 累加的和。
$$
\nabla E(R(\tau))_{\tau \sim P_{\theta}(\tau)}=\nabla \sum_{\tau}R(\tau)P_{\theta}(\tau)\\
=\sum_{t}R(\tau)\nabla P_{\theta}(\tau)\\
=R(\tau_1)\nabla P_\theta(\tau_1)+R(\tau_2)\nabla P_\theta(\tau_2)+...+R(\tau_t)\nabla P_\theta(\tau_t)
$$
我们要求的是期望回报对模型参数 $\theta$ 的梯度，等于对于所有可能的Trajectory，它的reward值乘以概率对于 $\theta$ 的梯度进行累加。模型参数朝着这个梯度方向将会使得期望增大，而对于每一个$\tau$而言：

$\tau$的reward为正，则说明模型参数朝着$\tau$的概率对模型参数的梯度方向，会使得这个$\tau$的得分增大，同时$\tau$的概率也会增大；

而$\tau$的reward为负，则说明模型模型参数朝着$\tau$的概率对模型参数的梯度相反方向，会使这个$\tau$的得分增大，同时$\tau$的概率会下降。

期望的梯度代表能够让期望增大的方向，tau概率的梯度表示能够让$\tau$概率增大的方向，$\tau$的reward值为正的时候，说明$\tau$的梯度方向对期望增大的方向是具有增益的，反之说明是具有减益的，

也就是说我们当一条Trajectory的reward大于0的时候，想要整体期望变大，我们就要将这条Trajectory的概率变大；当一条Trajectory的reward小于0的时候，想要整体期望变大，我们就要将这条Trajectory的概率变小
$$
\nabla E(R(\tau))_{\tau \sim P_{\theta}(\tau)}=\nabla \sum_{\tau}R(\tau)P_{\theta}(\tau)\\
=\sum_{\tau}R(\tau)\nabla P_{\theta}(\tau)\\
=\sum_{\tau}R(\tau)\nabla P_{\theta}(\tau)\frac{P_{\theta}(\tau)}{P_{\theta}(\tau)}\\
=\sum_{\tau}P_{\theta}(\tau)R(\tau)\frac{\nabla P_{\theta}(\tau)}{P_{\theta}(\tau)}
$$
进行一些数学变换后我们就可以得到一部分期望的形式，此时我们可以用采用采样求平均值的形式来近似期望值，从而去掉概率值的部分
$$
\nabla E(R(\tau))_{\tau \sim P_{\theta}(\tau)}=\nabla \sum_{\tau}R(\tau)P_{\theta}(\tau)\\
=\sum_{\tau}R(\tau)\nabla P_{\theta}(\tau)\\
=\sum_{\tau}R(\tau)\nabla P_{\theta}(\tau)\frac{P_{\theta}(\tau)}{P_{\theta}(\tau)}\\
=\sum_{\tau}P_{\theta}(\tau)R(\tau)\frac{\nabla P_{\theta}(\tau)}{P_{\theta}(\tau)}\\
=\textcolor{blue}{\sum_{\tau}P_{\theta}(\tau)}R(\tau)\frac{\nabla P_{\theta}(\tau)}{P_{\theta}(\tau)}\\
≈\frac{1}{N} \sum_{n=1}^{N} R(\tau^n) \frac{\nabla P_{\theta}(\tau^n)}{P_{\theta}(\tau^n)}
$$
到这里其实我们已经完成了用采样来近似梯度的任务了，只要我们知道了每一个Trajectory，就可以直接计算出对于$\theta$的梯度了，还是和之前一样，从公式中可以看出对于单条Trajectory，当reward为正的时候，概率变大则总期望变大，当reward为负的时候，概率变小则总期望变小。

另一种解读，只要我们采样几个Trajectory概率和其对于网络参数的梯度，及其return值，就可以近似计算出整体期望对于网络参数的梯度，也就可以用这个梯度来更新网络参数。

再根据$\log$函数的求导公式，我们可以变成如下形式：
$$
\nabla E(R(\tau))_{\tau \sim P_{\theta}(\tau)}=\nabla \sum_{\tau}R(\tau)P_{\theta}(\tau)\\
=\sum_{\tau}R(\tau)\nabla P_{\theta}(\tau)\\
=\sum_{\tau}R(\tau)\nabla P_{\theta}(\tau)\frac{P_{\theta}(\tau)}{P_{\theta}(\tau)}\\
=\sum_{\tau}P_{\theta}(\tau)R(\tau)\frac{\nabla P_{\theta}(\tau)}{P_{\theta}(\tau)}\\
=\textcolor{blue}{\sum_{\tau}P_{\theta}(\tau)}R(\tau)\frac{\nabla P_{\theta}(\tau)}{P_{\theta}(\tau)}\\
≈\frac{1}{N} \sum_{n=1}^{N} R(\tau^n) \frac{\nabla P_{\theta}(\tau^n)}{P_{\theta}(\tau^n)}\\
=\frac{1}{N} \sum_{n=1}^{N} R(\tau^n) \nabla \log P_\theta(\tau^n)
$$
那么怎么计算当前Trajectory的概率呢？那就是条件概率公式了


$$
\nabla E(R(\tau))_{\tau \sim P_{\theta}(\tau)}=\nabla \sum_{\tau}R(\tau)P_{\theta}(\tau)\\
=\sum_{\tau}R(\tau)\nabla P_{\theta}(\tau)\\
=\sum_{\tau}R(\tau)\nabla P_{\theta}(\tau)\frac{P_{\theta}(\tau)}{P_{\theta}(\tau)}\\
=\sum_{\tau}P_{\theta}(\tau)R(\tau)\frac{\nabla P_{\theta}(\tau)}{P_{\theta}(\tau)}\\
=\textcolor{blue}{\sum_{\tau}P_{\theta}(\tau)}R(\tau)\frac{\nabla P_{\theta}(\tau)}{P_{\theta}(\tau)}\\
≈\frac{1}{N} \sum_{n=1}^{N} R(\tau^n) \frac{\nabla P_{\theta}(\tau^n)}{P_{\theta}(\tau^n)}\\
=\frac{1}{N} \sum_{n=1}^{N} R(\tau^n) \nabla \log P_\theta(\tau^n)\\
=\frac{1}{N} \sum_{n=1}^{N} R(\tau^n) \nabla \log \prod_{t=1}^{T_n} P_\theta(a^t_n\mid s^t_n)\\
$$
公式含义是对于所有的Trajectory随机采样N个，对每一个计算：该Trajectory的reward：$R(\tau^n)$乘以$\nabla \log P_{\theta}$，然后累加后取平均值

对于当前Trajectory的从头到尾的state和action，应用条件概率公式即可计算出整条Trajectory的概率，而我们引用log的作用此时就显现出来了，我们可以把连乘变成连加
$$
\nabla E(R(\tau))_{\tau \sim P_{\theta}(\tau)}=\nabla \sum_{\tau}R(\tau)P_{\theta}(\tau)\\
=\sum_{\tau}R(\tau)\nabla P_{\theta}(\tau)\\
=\sum_{\tau}R(\tau)\nabla P_{\theta}(\tau)\frac{P_{\theta}(\tau)}{P_{\theta}(\tau)}\\
=\sum_{\tau}P_{\theta}(\tau)R(\tau)\frac{\nabla P_{\theta}(\tau)}{P_{\theta}(\tau)}\\
=\textcolor{blue}{\sum_{\tau}P_{\theta}(\tau)}R(\tau)\frac{\nabla P_{\theta}(\tau)}{P_{\theta}(\tau)}\\
≈\frac{1}{N} \sum_{n=1}^{N} R(\tau^n) \frac{\nabla P_{\theta}(\tau^n)}{P_{\theta}(\tau^n)}\\
=\frac{1}{N} \sum_{n=1}^{N} R(\tau^n) \nabla \log P_\theta(\tau^n)\\
=\frac{1}{N} \sum_{n=1}^{N} R(\tau^n) \nabla \log \prod_{t=1}^{T_n} P_\theta(a^t_n\mid s^t_n)\\
=\frac{1}{N} \sum_{n=1}^{N} R(\tau^n)   \sum_{t=1}^{T_n} \nabla \log P_\theta(a^t_n\mid s^t_n)\\
=\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R(\tau^n)    \nabla \log P_\theta(a^t_n\mid s^t_n)\\
$$
此时公式代表的含义是，对于所有可能的Trajectory随机采样N个，对于每一个Trajectory进行每一步的条件概率的log值对于模型参数的梯度，进行累加，最后平均一下，就是期望最大的梯度，用这个梯度乘以学习率来更新神经网络的参数，就是Policy gradient，我们去掉求导，获得如下表达式
$$
\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R(\tau^n) \log P_\theta(a^t_n\mid s^t_n)\\
$$
也就是找到让上述表达式尽可能大的$\theta$，就是我们要求的神经网络的参数，这个表达式的含义也很容易看出，当前Trajectory的reward：$R(\tau^n)$是大于0的，就增加当前Trajectory所有步中：当前状态下采取当前action的概率，如果当前Trajectory的reward：$R(\tau^n)$是小于0的，就减少当前Trajectory所有步中：当前状态下采取当前action的概率。

那么实际我们应该怎么训练呢？我们在期望值前面加上负号，作为loss
$$
Loss=-\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} \textcolor{blue}{R(\tau^n)} \log \textcolor{red}{P_\theta(a^t_n\mid s^t_n)}\\
$$
举个例子，我们定义一个卷积神经网络，输入是游戏画面，也就是state，经过卷积神经网络后输出四个神经元，经过softmax后代表四个动作的概率，这四个概率值就是损失函数中的红色部分，我们让网络连续玩n场游戏，得到n个Trajectory和分别对应的reward值。
$$
\tau^1->R(\tau^1)\\
\tau^2->R(\tau^2)\\
...\\
\tau^n->R(\tau^n)\\
$$
请记住我们对于每一步的action都是按照概率进行采样，而不是选取最大值，不然就不会有多条Trajectory了。

此时我们得到了损失函数中的所有值，可以进行一个batch的训练了，更新神经网络，然后再玩n场游戏，再获得n个Trajectory，然后再训练神经网络，依次循环。这种更新策略叫做on policy，也就是我们采集训练数据的policy和我们训练的policy是一个，但是问题在于我们大部分时间都在采集数据，训练过程会很慢，这也是ppo算法想要解决的问题。

再回顾一下我们损失函数的直观意义，

当前Trajectory的reward：$R(\tau^n)$是大于0的，就增加当前Trajectory所有步中：当前状态下采取当前action的概率，如果当前Trajectory的reward：$R(\tau^n)$是小于0的，就减少当前Trajectory所有步中：当前状态下采取当前action的概率。

但是这其实是不合理的：

1.我们是否增大或者减少在s状态下采用a动作的概率，应该看做了这个动作之后----到游戏结束之前累积的reward，而不应该是整个Trajectory累积的reward，因为一个动作只会影响后续行为的reward，而不会影响之前行为的reward，举个实际例子，在玩推箱子的过程中，在一个Trajectory中如果reward小于0，是否代表整个Trajectory的所有行为（行为就是状态加动作的一对）概率都要减少呢？不一定，有可能是中间某个行为导致的整体reward小于0了，因为一个行为只会影响这个行为之后累积的reward，所以我们希望不要简单的以整个Trajectory的reward作为每一个行为的奖励值，而是用每个行为之后所累积的reward来作为每个行为的奖励值。

2.一个行为是可以对到结束的reward产生影响的，但是这个影响只会影响接下来的几步，而且是逐步衰减的，后面的reward更多的是由后面的行为影响的，这是感性的理解，并无法用数学证明，可以想象游戏过程中大部分情况下其实是当下做的操作对后续几个操作影响最大，很少出现一步走错，满盘皆输的情况。

根据这两点我们要修改公式：
$$
Loss=-\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} \textcolor{blue}{R(\tau^n)} \log \textcolor{red}{P_\theta(a^t_n\mid s^t_n)} \quad 
\textcolor{blue}{R(\tau^n)}->\textcolor{blue}{\sum_{t^`=t}^{T_n} \gamma^{t^`-t}r^n_{t^`}=R^n_t}\\
=-\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R^n_t \nabla\log \textcolor{red}{P_\theta(a^t_n\mid s^t_n)}
$$
我们把整个Trajectory的return由：整个Trajectory的reward累积：$R(\tau^n)$--->改成当前步t到游戏结束的reward的衰减累积：$R^n_t$，前面还要加上一个衰减因子$\gamma$，$\gamma$小于1，当$t^`$越来越大的时候，当前动作对reward影响越小，呈指数衰减，现在我们可以用$R^n_t$表示当前t动作对当前Trajectory的reward的影响，而不是简单的以一整个Trajectory的reward作为所有动作的return。

现在我们还要考虑一个问题，在好的局势下，不论做什么动作都能得到正的reward，在坏的局势下，不论做什么动作都能得到负的reward，以好的为例，算法会增加所有动作的概率，reward大的动作的概率会增加的大一些，但是这样会让训练很慢，最好是能够让相对好的动作概率增大，相对不那么好的动作概率减少，可以对所有动作的reward减去一个baseline，那么就可以让reward展示的是当前动作相对于其他动作的价值，而不是绝对价值。
$$
Loss=-\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} \textcolor{blue}{R(\tau^n)} \log \textcolor{red}{P_\theta(a^t_n\mid s^t_n)} \quad 
\textcolor{blue}{R(\tau^n)}->\textcolor{blue}{\sum_{t^`=t}^{T_n} \gamma^{t^`-t}r^n_{t^`}=R^n_t}\\
=-\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R^n_t \nabla\log {P_\theta(a^t_n\mid s^t_n)}\\
=-\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} (R^n_t - B(s^n_t)) \nabla\log {P_\theta(a^t_n\mid s^t_n)}
$$
$B(s^n_t)$怎么计算后面讲，也需要用到神经网络进行估算

接下来还要讲解几个概念：

Action-Value Function：$R^n_t$是当前Trajectory：t动作后的所有动作reward的衰减累加值，但是Trajectory实际数量几乎无限，n再大，也是要在众多Trajectory进行一步随机采样，方差很大，训练不稳定（这里解释一下，如果我们把$R^n_t$看作某一个状态s下动作a所产生的return值看待，那么就应该采样到状态s下动作a之后所有可能的Trajectory，但是其实我们仅仅是在当前Trajectory下进行计算的，就会产生方差很大，训练不稳定）。那么能不能有一个函数帮助我们估计一下这个行为得到的reward的期望呢？

Action_ValueFunction：在一条Trajectory中在state s下，做出Action a，期望的回报，动作价值函数
$$
Q_\theta(s,a)
$$
State_Value Function：在一条Trajectory中在state s下，不论做任何动作，得到期望的回报，状态价值函数
$$
V_\theta(s)
$$
Advantage Function：在一条Trajectory中在state s下，做出Action a，比其他动作能带来多少优势。就是动作价值函数减去状态价值函数。（请注意A表示优势价值，Q表示状态价值，不要弄反了）
$$
A_\theta(s,a)=Q_\theta(s,a)-V_\theta(s)
$$
原来我们的$R^n_t - B(s^n_t)$就是想表示优势函数的意思，现在我们可以用Advantage Function代替了：

也就意味着，之前对于一个Trajectory中t动作的好坏评价标准由t步实际$R^n_t - B(s^n_t)$变成了Advantage Function$A_\theta(s^t_n,a^t_n)$
$$
\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_\theta(s^t_n,a^t_n) \nabla\log {P_\theta(a^t_n\mid s^t_n)}
$$
那么怎么计算优势价值函数呢？动作价值函数和状态价值函数有什么关系呢？动作价值函数可以由状态价值函数进行推导
$$
Q_\theta(s_t,a)=r_t+\gamma*V_\theta(s_{t+1})
$$
上面的公式代表在一条Trajectory中t步中$s_t$状态下，做出动作a，期望得到return的值，也就是动作价值的值，等于：当前步骤t得到的reward：$r_t$ + (系数$\gamma$ * (下一步t+1的状态价值))，我们把这个等式代入优势函数，发现优势函数就只有状态价值函数了
$$
A_\theta(s_t,a)=r_t+\gamma*V_\theta(s_{t+1})-V_\theta(s_{t})
$$
上述公式的意思是，在一条Trajectory中t步$s_t$状态下a动作的优势价值等于当前动作的reward：$r_t$+系数$\gamma$ * 下一步t+1的状态价值-当前步t的状态价值，去掉系数可以理解为当前步骤的reward加上做完动作后的状态价值增量。对于大模型生成的例子中就是我们有一条生成数据，Trajectory，在t位置的优势价值就等于t位置的reward+系数$\gamma$ *下一个位置t+1的状态价值-当前位置t的状态价值。

本来我们需要两个网络分别拟合动作价值函数和状态价值函数，现在只需要训练一个状态价值函数就可以拟合一个动作的优势价值了。

上面的动作价值函数计算中，我们是对reward进行一步采样，因为在动作价值函数里，状态和动作都是固定的，得到的reward都是固定的，所以上面的公式推导都是等号，但是状态价值函数中状态是固定的，而动作不固定，现在我们对下一步的状态价值函数也进行reward和action的采样，对Trajectory下一步的reward和action进行采样
$$
V_\theta(s_{t+1})≈r_{t+1}+\gamma*V_\theta(s_{t+2})
$$
上述公式表示t+1步的状态价值约等于t+1步的reward+系数*t+2步的状态价值

再次代入动作价值函数中得到：
$$
Q_\theta(s_t,a)=r_t+\gamma*(r_{t+1}+\gamma*V_\theta(s_{t+2}))
$$
再次代入优势价值函数中得到：
$$
A_\theta(s_t,a)=r_t+\gamma*(r_{t+1}+\gamma*V_\theta(s_{t+2}))-V_\theta(s_{t})
$$
以此类推，我们可以对优势函数进行一步、两步、三步或者全部进行采样，一步采样意味着t步优势价值考虑到t+1步的状态价值，两步采样意味着t步优势价值考虑到t+2步的状态价值...
$$
A^1_\theta(s_t,a)=r_t+\gamma*V_\theta(s_{t+1})-V_\theta(s_{t})\\
A^2_\theta(s_t,a)=r_t+\gamma*r_{t+1}+\gamma^2*V_\theta(s_{t+2})-V_\theta(s_{t})\\
A^3_\theta(s_t,a)=r_t+\gamma*r_{t+1}+\gamma^2*r_{t+2}+\gamma^3*V_\theta(s_{t+3})-V_\theta(s_{t})\\
A^4_\theta(s_t,a)=r_t+\gamma*r_{t+1}+\gamma^2*r_{t+2}+\gamma^3*r_{t+3}+...+\gamma^T*r_{T}-V_\theta(s_{t})\\
$$
上述公式表述一条Trajectory中t步$s_t$状态下a动作的优势价值等于对于后续所有步的reward衰减求和后减去t步的状态价值，采样的步数越多，方差越大，但是偏差越小，因为采用更多实际数据的reward，采样的步数越少，越多的部分的return是由状态价值函数V估算，越能反映return的期望，方差越小，但是系统偏差越大

为了让式子简介一些我们定义一个中间变量，
$$
\delta^v_t=r_t+\gamma*V_\theta(s_{t+1})-V_\theta(s_{t})\\
\delta^v_{t+1}=r_{t+1}+\gamma*V_\theta(s_{t+2})-V_\theta(s_{t+1})\\
$$
上述第一个公式表示当前Trajectory在t步采取特定动作带来的优势价值，第二个公式表示当前Trajectory在t+1步采取特定动作带来的优势价值，把优势函数的一步采样、两步采样、三步采样的公式用中间变量表达式带入后如下：
$$
A^1_\theta(s_t,a)=\delta^v_t\\
A^2_\theta(s_t,a)=\delta^v_t+\gamma\delta^v_{t+1}\\
A^3_\theta(s_t,a)=\delta^v_t+\gamma\delta^v_{t+1}+\gamma^2\delta^v_{t+2}\\
$$
那么我们在进行优势函数计算时我们应该采样几个呢？GAE优势函数的答案是全部
$$
Generalized Advantage Estimation（GAE）\\
A^{GAE}_\theta(s_t,a)=(1-\lambda)(A^1_\theta+\lambda *A^2_\theta+\lambda^2 *A^3_\theta+...)\\
\lambda=0.9:\\
A^{GAE}_\theta(s_t,a)=0.1A^{1}_\theta+0.09A^{2}_\theta+0.081A^{3}_\theta+...
$$
它通过给优势函数进行一步采样、两步采样、三步采样...并分配不同的权重后累加来表示最终的GAE优势函数，上述公式表示在$s_t$状态下采取动作a的优势=0.1\*当前步1步采样的优势价值+0.09\*当前步2步采样的优势价值+......

我们带入中间变量到GAE优势函数表达式，然后对表达式进行整理
$$
A^{GAE}_\theta(s_t,a)=(1-\lambda)(A^1_\theta+\lambda *A^2_\theta+\lambda^2 *A^3_\theta+...)\\
=(1-\lambda)(\delta^v_{t}+\lambda *(\delta^v_t+\gamma\delta^v_{t+1})+\lambda^2 *(\delta^v_t+\gamma\delta^v_{t+1}+\gamma^2\delta^v_{t+2})+...)\\
=(1-\lambda)(\delta^v_{t}(1+\lambda+\lambda^2+...))+\gamma\delta^v_{t+1}*(\lambda+\lambda^2+...)+...)\\
=(1-\lambda)(\delta^v_{t}\frac{1}{1-\lambda}+\gamma\delta^v_{t+1}\frac{\lambda}{1-\lambda}+...)\\
=\sum_{b=1}^{∞}(\gamma\lambda)^b\delta^v_{t+b}
$$
它表示在状态st时做动作a的优势，并且平衡了采样不同步带来的方差和偏差的问题。

最后再来看一下我们来之不易的几个公式：
$$
\delta^v_t=r_t+\gamma*V_\theta(s_{t+1})-V_\theta(s_{t})\\
A^{GAE}_\theta(s_t,a)=\sum_{b=1}^{∞}(\gamma\lambda)^b\delta^v_{t+b}\\
\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_\theta^{GAE}(s^t_n,a^t_n) \nabla\log {P_\theta(a^t_n\mid s^t_n)}
$$
第三个就是我们策略梯度的优化目标函数，目的是让这个函数的值越大越好，

![image-20250625161518438](./assets/image-20250625161518438.png)

这个状态价值函数我们用一个神经网络来拟合，一般和策略函数共用网络参数，只是最后一层不同，状态价值函数的最后一层只要输出一个单一的值来代表当前状态的价值即可：
$$
Label=\sum^{T_n}_{t^`=t}\gamma^{t^`-t}r^n_{t^`}
$$
怎么训练价值网络呢，那就是统计当前步t到Trajectory结束所有的reward的衰减加和作为label，让价值网络去拟合这个return值即可，现在反过来看，其实就是$R^n_t$这个值，我们不再用一步采样出的实际Trajectory来进行计算，而是用用一个和策略函数共用网络参数的神经网络来拟合。现在请记住：状态价值函数就是一个估计的$R^n_t$，现在再反过来看之前的优势价值函数公式就明了了，
$$
A^1_\theta(s_t,a)=r_t+\gamma*V_\theta(s_{t+1})-V_\theta(s_{t})\\
A^2_\theta(s_t,a)=r_t+\gamma*r_{t+1}+\gamma^2*V_\theta(s_{t+2})-V_\theta(s_{t})\\
A^3_\theta(s_t,a)=r_t+\gamma*r_{t+1}+\gamma^2*r_{t+2}+\gamma^3*V_\theta(s_{t+3})-V_\theta(s_{t})\\
A^4_\theta(s_t,a)=r_t+\gamma*r_{t+1}+\gamma^2*r_{t+2}+\gamma^3*r_{t+3}+...+\gamma^T*r_{T}-V_\theta(s_{t})\\
$$
$A^1_\theta(s_t,a)$就是t步到t步的$R^t_t$用Trajectory中的实际值计算，t+1到最后的$R^{t+1}_t$使用状态价值函数来估计

$A^2_\theta(s_t,a)$就是t步到t步的$R^t_{t+1}$用Trajectory中的实际值计算，t+1到最后的$R^{t+2}_t$使用状态价值函数来估计

也就是说采样步越多，使用Trajectory中的实际值越多，状态价值函数估计的值越少。

有了上述这些知识准备我们就可以来学习ppo算法了

### Proximal Policy Optimization(PPO)邻近策略优化

我们之前讲过on policy的训练方法，采集数据用的模型和训练的模型是同一个模型，带来的问题是采集的数据只能用一次就要进行丢弃，要重新采集再进行训练，所以训练的速度非常慢，如果我们采集数据的模型和训练的模型不是同一个，并且采集数据可以被用来多次训练，那就大大提高训练的速度，我们先来看一个例子，老师针对小明的表现来表扬或者批评小明，老师表扬小明，小明就增加老师表扬的行为，老师批评小明，小明就减少老师批评的行为，这就是一个on policy的训练过程，因为老师表扬或者批评的和调整的都是小明，那对于其他同学呢，能根据老师对小明言行的批评或者表扬来调整自己的言行，这就是off policy，老师批评小明玩手机，而你上课玩手机的概率比小明还大，那么你调整上课玩手机的概率比小明还要多一些，如果你上课玩手机概率比小明少，那么你调整上课玩手机的概率就比小明少一些。

#### 重要性采样：

我们想要求f(x)的期望，f(x)服从分布p(x)，根据期望公式等于对每一个可能的x，求f(x)*p(x)的累加
$$
E(f(x))_{x\sim p(x)}=\sum^{}_{x}f(x)*p(x)\\
=\sum^{}_{x}f(x)*p(x)\frac{q(x)}{q(x)}\\
=\sum^{}_{x}f(x)\frac{p(x)}{q(x)}*q(x)\\
=E(f(x)\frac{p(x)}{q(x)})_{x\sim q(x)}\\
≈\frac{1}{N}{\sum^{N}_{n=1}f(x)\frac{p(x)}{q(x)}}_{x\sim q(x)}
$$
我们就可以在q(x)分布下采样，计算$f(x)\frac{p(x)}{q(x)}$的期望，再进一步转化后的期望约等于x在服从q(x)分布下采样N条记录求均值。

我们用重要性采样来更新我们的重要性函数的梯度公式，这样我们就可以把on policy的训练替换成off policy的训练，我们用参考的策略$\theta^、$来采样，计算参考策略$\theta$的优势函数，然后用它来更新我们的训练策略$\theta$，只需要在公式中加上重要性采样的系数$\frac{p_{\theta}(a^t_n|s^t_n)}{p_{\theta^、}(a^t_n|s^t_n)}$，这个公式也很符合直觉，拿老师教育学生的例子举例，$\theta$是我的策略，$\theta^`$是小明的策略，$\theta$的优势函数就是老师对小明的批评或者表扬，你不能直接用老师对小明的批评或者表扬来更新自己的策略，比如小明上课玩手机，老师批评小明，小明上课玩手机的概率是百分之十，你上课玩手机的概率是百分之二十，那么你在更新自己玩手机的概率时，强度应该是小明的两倍
$$
\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_\theta^{GAE}(s^t_n,a^t_n) \nabla\log {P_\theta(a^t_n\mid s^t_n)}\\
=\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_{\theta^`}^{GAE}(s^t_n,a^t_n) \frac{P_\theta(a^t_n|s^t_n)}{P_{\theta^`}(a^t_n|s^t_n)} \nabla\log {P_\theta(a^t_n\mid s^t_n)}\\
$$
理解一下公式，对于神经网络的参数$\theta$，当某个动作的GAE优势函数大于0的时候，我们希望这个动作的概率也变大，当某个动作的GAE优势函数小于0的时候，我们希望这个动作的概率也变小，本来已经很完美了，但是没有解决一个问题：当神经网络更新参数$\theta$后，用来拟合价值的网络就不能再用了，除非再用调整后的神经网络再训练新的拟合价值的网络，那就又变成了on policy的模式了。

接着再用log公式的求导公式代入表达式
$$
\nabla \log f(x)=\frac{\nabla f(x)}{f(x)}\\
\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_{\theta^`}^{GAE}(s^t_n,a^t_n) \frac{p_\theta(a^t_n|s^t_n)}{p_{\theta^`}(a^t_n|s^t_n)} \nabla\log {P_\theta(a^t_n\mid s^t_n)}\\
=\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_{\theta^`}^{GAE}(s^t_n,a^t_n) \frac{P_\theta(a^t_n|s^t_n)}{P_{\theta^`}(a^t_n|s^t_n)} \frac{\nabla P_\theta(a^t_n|s^t_n)}{P_{\theta}(a^t_n|s^t_n)}\\
=\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_{\theta^`}^{GAE}(s^t_n,a^t_n) \frac{\nabla P_\theta(a^t_n|s^t_n)}{P_{\theta^`}(a^t_n|s^t_n)}
$$
上述公式是梯度公式，我们去掉求梯度，并加上负号，就变成了ppo算法的损失函数
$$
Loss=-\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A_{\theta^`}^{GAE}(s^t_n,a^t_n) \frac{ P_\theta(a^t_n|s^t_n)}{P_{\theta^`}(a^t_n|s^t_n)}
$$
可以看到，是用参考的策略$\theta^{、}$进行采样计算优势函数，用训练的策略$\theta$做某个动作的概率**除以**参考策略$\theta^{、}$做某个动作的概率来调整优势函数，这样就可以用参考策略进行数据采样，并且采样的数据也可以多次用来训练我们的policy，但是有一点限制，就是参考策略和训练策略不能在同一情况下给出各种动作概率分布的差别过大，还是拿老师教育学生举例，参考的学生不能和你差距太大，不然你很难学到对你有用的经验和教训。比如你是一个优秀的学生，老师对于一个坏学生的批评和表扬对你的意义就不大。

如何给我们的loss函数增加训练的策略不能和参考的策略分布相差太大这种约束呢？那就是加上KL散度，KL散度就是描述两个概率分布相似程度的指标，两个概率分布完全一致，他们的KL散步为0，分布越不一致，KL散度越大。$\beta$可以调整KL散度约束的大小，
$$
Loss_{ppo}=-\frac{1}{N} \sum^{N}_{n=1} \sum^{T_n}_{t=1} A^{GAE}_{\theta^`}(s^{t}_{n},a^{t}_{n}) \frac {P_{\theta}(a^{t}_{n}|s^{t}_{n})} {P_{\theta^`}(a^{t}_{n}|s^{t}_{n})} + \beta KL( P_{\theta} , P_{\theta^`})\\
Loss_{ppo2}=-\frac{1}{N} \sum^{N}_{n=1} \sum^{T_n}_{t=1} \min ( \textcolor{red} {A^{GAE}_{\theta^`}(s^{t}_{n},a^{t}_{n}) \frac {P_{\theta}(a^{t}_{n}|s^{t}_{n})} {P_{\theta^`}(a^{t}_{n}|s^{t}_{n})}} , \textcolor{blue} {clip(\frac {P_{\theta}(a^{t}_{n}|s^{t}_{n})} {P_{\theta^`}(a^{t}_{n}|s^{t}_{n})} , 1-\epsilon ,1+\epsilon ) A^{GAE}_{\theta^`}(s^{t}_{n},a^{t}_{n})})
$$
ppo2算法还有一种实现，就是通过阶段函数来替代KL散度，防止训练的策略和参考的策略偏差过大，可以看一下红蓝部分，红色部分是原始的公式，蓝色部分是一个阶段函数，阶段函数中有三个部分，如果第一个部分在第二部分和第三部分之间，那么就返回它本身的值，如果小于第二部分，就返回第二部分值，如果大于第三部分，就返回第三部分值，这就限制了第一部分的值应该在1附近，也就是两个策略分布不能相差太大的意思，假如优势函数的值为正值，那么就应当调整P\theta使他尽可能大，但是当调整到足够大，是参考策略的1.2倍了，那就不能再调整了，同样如果优势函数为负值，那么就应当调整训练网络的概率使它尽可能小，但是当小到参考策略的0.8倍时，就不能再小了。

现在总结一下，我们有了一个ppo算法的损失函数，它需要两个神经网络$\theta$和$\theta^{、}$，我们需要计算这两个神经网络在一条trajectory上每一步的概率，以及$\theta^{、}$网络在对应步上的GAE优势价值，其中GAE优势价值需要状态价值拟合网络和reward奖励模型网络来共同计算。状态价值模型会给出每一步的状态价值，奖励模型会给出整个回答的score分数，但是回看一下我们的GAE的计算公式，
$$
A^1_\theta(s_t,a)=r_t+\gamma*V_\theta(s_{t+1})-V_\theta(s_{t})\\
A^2_\theta(s_t,a)=r_t+\gamma*r_{t+1}+\gamma^2*V_\theta(s_{t+2})-V_\theta(s_{t})\\
A^3_\theta(s_t,a)=r_t+\gamma*r_{t+1}+\gamma^2*r_{t+2}+\gamma^3*V_\theta(s_{t+3})-V_\theta(s_{t})\\
A^4_\theta(s_t,a)=r_t+\gamma*r_{t+1}+\gamma^2*r_{t+2}+\gamma^3*r_{t+3}+...+\gamma^T*r_{T}-V_\theta(s_{t})\\
$$
我们会发现，其实我们需要每一步的reward才能计算GAE，那么怎么得到每一步的reward呢？在后面大模型强化学习中我们可以看到，使用的方式是对于每一步的reward等于每一步的score+kl*-0.2，但是我们的score只有最后一个token是有的，那么在最后一步之前的score就都取0，也就意味着除了最后一步外其他步的reward其实就是对应步训练模型和基准模型的kl\*-0.2，那么岂不是我们就不考虑前面步对于最终结果的效果影响而只考虑是和基准模型的相似度了么？但是别忘了我们的GAE是把1步采样、2步采样...所有步采样都综合起来考虑了
$$
A^{GAE}_\theta(s_t,a)=(1-\lambda)(A^1_\theta+\lambda *A^2_\theta+\lambda^2 *A^3_\theta+...)\\
=(1-\lambda)(\delta^v_{t}+\lambda *(\delta^v_t+\gamma\delta^v_{t+1})+\lambda^2 *(\delta^v_t+\gamma\delta^v_{t+1}+\gamma^2\delta^v_{t+2})+...)\\
=(1-\lambda)(\delta^v_{t}(1+\lambda+\lambda^2+...))+\gamma\delta^v_{t+1}*(\lambda+\lambda^2+...)+...)\\
=(1-\lambda)(\delta^v_{t}\frac{1}{1-\lambda}+\gamma\delta^v_{t+1}\frac{\lambda}{1-\lambda}+...)\\
=\sum_{b=1}^{∞}(\gamma\lambda)^b\delta^v_{t+b}
$$
也就是说，一步采样的$A^1$，就是当前步的(kl*-0.2) + (下一步的拟合状态价值\*$\gamma$) - 当前步的拟合状态价值

两步采样的$A^2$，就是当前步(t的kl\*-0.2) + (t+1步的kl\*-0.2)\*$\gamma$ + (t+2步的拟合状态价值\*$\gamma^2$) - 当前步的拟合状态价值
$$
{R(\tau^n)}->\textcolor{blue}{\sum_{t^`=t}^{T_n} \gamma^{t^`-t}r^n_{t^`}=R^n_t}\\
Label=\sum^{T_n}_{t^`=t}\gamma^{t^`-t}r^n_{t^`}
$$
还记得我们说的拟合状态价值其实就是一个估计的$R^n_t$，也就是一个估计的当前步t到游戏结束的reward的衰减累积：$R^n_t$，所以其实我们还是考虑了前面步对于最终结果的影响的，用的是在n步采样中对于n步后到结束的估计reward的衰减累积来影响的，那么问题来了，怎么去训练这个网络呢？我们知道$R^n_t$是当前Trajectory：t动作后的所有动作reward的衰减累加值，我们还是无法知道怎么计算每一步动作的reward！



