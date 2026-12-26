# 从原子坐标到 Deep-TDA 集体变量

一个网络能把共角、共边和共面分得很开，为什么放进动力学以后却推不动原子？从一个神经元开始，把输入梯度、损失函数和原子力分别算出来。

**[阅读完整讲义 · DeepTDA.md](DeepTDA.md)**

![人工训练数据得到的输出等值线和输入导数](figures/map.png)

## 从哪里开始

|问题|对应内容|
|---|---|
|机器学习势、判别变量与偏置势各自负责什么|第一章|
|两个原始变量如何变成一个判别坐标|第二章，协方差与 Fisher 判据|
|为什么用均值和标准差训练|第三、四章，神经元、链式法则和逐样本梯度|
|分子结构、周期像、标签如何准备|第五章|
|怎样训练、导出并检查模型|第六、七章，PyTorch、TorchScript 与 PLUMED|
|什么时候需要路径信息|第八章，TPI-Deep-TDA 和承诺概率|

## 动手做

从仓库根目录运行。示例在 CPU、Python 3.11、PyTorch 2.5.1 上测试。训练只需 PyTorch，最后两条命令另需支持 PYTORCH_MODEL 且 LibTorch 兼容的 PLUMED。

```bash
cd examples
python train.py
plumed driver --plumed probe.dat --ixyz probe.xyz --length-units A
plumed driver --plumed force.dat --ixyz force.xyz --length-units A
```

比较 Python 与 PROBE 的输出，再把 E 中两个偏置能之差换算成原子力。第七章给出一次运行的手算过程。

网络由人工生成的三团点训练。三原子探针用距离的数值模拟第二个输入，专门用于验证接口。请另外为实际体系构造描述符和训练数据。

## 相关讲义

[PLUMED 与 MetaD](https://github.com/wkpahuwkp98/plumed-metadynamics)　[Deep-TDA](DeepTDA.md)　[TPS](https://github.com/wkpahuwkp98/transition-path-sampling)

其他主题可参阅 [FSSH 与非绝热动力学](https://github.com/wkpahuwkp98/cp2k-nac-fssh/blob/main/FSSH.md) 和 [激子与激发态的多体理论](https://github.com/wkpahuwkp98/gw-bse-wannier-lrtddft/blob/main/exciton-tddft.md)。
