# 计算机视觉实验八：基于自编码器的 MNIST 图像重建


## 一、实验目的

1. 理解自编码器由编码器、低维隐表示和解码器组成的基本结构。
2. 使用 PyTorch 构建全连接自编码器，将 28 × 28 的 MNIST 手写数字图像压缩为 64 维表示，再重建为原始尺寸。
3. 使用均方误差训练模型，观察重建损失随训练轮数的变化。
4. 对比原始图像与重建图像，分析信息瓶颈、像素级损失和重建模糊之间的关系。

## 二、实验原理

自编码器是一类以无监督方式学习数据表示的神经网络。编码器将高维输入压缩为低维隐向量，解码器再尽量从隐向量恢复输入：

$$
h=f_{\theta_e}(x),\qquad \hat{x}=g_{\theta_d}(h)
$$

本实验输入为展平后的 784 维向量，网络结构为：

```text
输入 784
  → 全连接 128 → ReLU
  → 全连接 64  → ReLU        （编码器，隐空间维度为 64）
  → 全连接 128 → ReLU
  → 全连接 784 → Sigmoid      （解码器，输出位于 [0, 1]）
```

MNIST 像素经 `ToTensor()` 归一化到 `[0, 1]`，因此输出层使用 Sigmoid。训练目标为均方误差：

$$
\mathcal{L}_{\mathrm{MSE}}
=\frac{1}{N}\sum_{i=1}^{N}\left(x_i-\hat{x}_i\right)^2
$$

实验中编码器把 784 维输入压缩到 64 维，压缩倍数为 `784 / 64 = 12.25`。隐层容量有限，模型必须保留重建数字所需的主要笔画和轮廓信息。

## 三、实验环境与项目结构

### 3.1 软件和硬件环境

| 项目 | 实际配置 |
|---|---|
| 操作系统 | Windows 11 家庭中文版，64 位 |
| CPU | 13th Gen Intel Core i7-13650HX |
| 深度学习设备 | CPU |
| IDE | PyCharm 2025.2.2 |
| Python | 3.13.5 |
| PyTorch | 2.16.0+cpu |
| Torchvision | 0.29.2+cpu |
| Matplotlib | 3.11.2 |
| 随机种子 | 42 |

依赖文件 [`requirements.txt`](requirements.txt) 的内容如下：

```text
torch==2.16.0
torchvision==0.29.2
matplotlib==3.11.2
```

### 3.2 项目结构

```text
ComputerVision-Lab08/
├── autoencoder.py               # 实验源码
├── requirements.txt             # 固定版本的依赖
├── .gitignore                   # 排除虚拟环境、缓存和数据集
├── README.md                    # 本实验报告
├── docs/
│   └── images/                  # 真实 PyCharm 运行截图
└── results/
    ├── training_log.csv         # 20 轮训练记录
    └── reconstruction.png       # 程序保存的高清重建结果
```

`.venv/`、`data/`、`__pycache__/` 和 `.idea/` 仅用于本机运行，已写入 `.gitignore`，不会进入 GitHub 仓库。MNIST 在第一次运行时自动下载到 `data/`。

### 3.3 环境验证截图

在 PyCharm 中打开项目后，IDE 自动将项目内的 `.venv` 识别为 Python 3.13 解释器。点击运行按钮，控制台输出的 Torchvision、Matplotlib、设备类型、随机种子和 MNIST 样本数如下。

<img width="1366" height="769" alt="image" src="https://github.com/user-attachments/assets/ef3689e9-ab8b-4ba0-a404-e0333a6c0e3b" />

*图 1　

## 四、实验步骤与代码

### 4.1 导入依赖并设置实验参数

代码先固定 Python、PyTorch 和 CUDA 的随机种子，再根据设备可用性选择 CPU 或 GPU。本机未检测到可用 CUDA，因此实际设备为 `cpu`。`PROJECT_DIR` 根据源码位置解析，保证从 PyCharm 或其他工作目录启动时都能正确定位项目文件。

```python
SEED = 42
NUM_EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
ROWS = 5

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

主要依赖包括 `torch`、`torch.nn`、`torch.optim`、`torchvision.datasets`、`transforms`、`DataLoader` 和 `matplotlib.pyplot`。环境截图见图 1。

### 4.2 定义自编码器模型

`Autoencoder` 继承 `nn.Module`。`encoder` 和 `decoder` 均使用 `nn.Sequential` 串联。前向传播时，输入先由编码器映射到 64 维隐向量，再送入解码器得到 784 维重建向量。

```python
class Autoencoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Encoder: 784 -> 128 -> 64
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        # Decoder: 64 -> 128 -> 784, then map pixels to [0, 1].
        self.decoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        return reconstruction
```

该网络共有 `218,192` 个可训练参数。隐藏层使用 ReLU，最后一层使用 Sigmoid，使输出连续落在 `[0, 1]` 内，与归一化后的像素范围一致。

<img width="1387" height="818" alt="image" src="https://github.com/user-attachments/assets/31a31844-7829-434d-89f7-77ebe046abdd" />

*图 2　

模型使用 `nn.MSELoss()` 作为重建损失，优化器使用学习率为 `1e-3` 的 Adam。训练集只做 `ToTensor()` 变换，不使用数据增强，因为本实验目标是尽可能忠实地重建输入。`DataLoader` 的批大小为 64，并启用随机打乱。

```python
model = Autoencoder().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

transform = transforms.Compose([transforms.ToTensor()])
train_dataset = datasets.MNIST(
    root=str(DATA_DIR),
    train=True,
    download=True,
    transform=transform,
)
generator = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=generator,
)
```

实际加载到的训练集为 60,000 张 28 × 28 灰度图。标签在下游没有参与重建损失计算，因此读取批次时写作 `inputs, _ = data` 或 `for inputs, _ in train_loader`。

<img width="1387" height="818" alt="image" src="https://github.com/user-attachments/assets/1d0388ce-4aa9-4250-80c6-938c7b9e97f1" />

*图 3　

### 4.4 前向传播、反向传播与训练

每个批次的训练过程如下：

1. 将图像搬运到实验设备，并用 `view(inputs.size(0), -1)` 将 `[B, 1, 28, 28]` 展平为 `[B, 784]`。
2. 前向传播得到重建结果，计算重建值与原始输入之间的 MSE。
3. 清空上一步梯度，执行反向传播，再由 Adam 更新参数。
4. 以样本数为权重累计整轮损失，输出这一轮所有批次的平均 MSE。

```python
def train_one_epoch() -> float:
    """Train for one epoch and return the sample-weighted mean MSE."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for inputs, _ in train_loader:
        inputs = inputs.to(device)
        inputs = inputs.view(inputs.size(0), -1)

        outputs = model(inputs)
        loss = criterion(outputs, inputs)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        total_samples += inputs.size(0)

    return total_loss / total_samples
```

外层的 `for epoch in range(NUM_EPOCHS)` 重复执行 20 轮；每轮结束后把轮次、平均 MSE 和耗时写入 `results/training_log.csv`，并立即刷新到磁盘。

<img width="1387" height="818" alt="image" src="https://github.com/user-attachments/assets/1d2ae10e-ec4d-4532-b415-efc4a4c37416" />


*图 4　
> 与参考代码的细微差别：参考代码直接打印每轮最后一个批次的 `loss.item()`；本实验保留相同的网络、损失、优化器、批大小和训练轮数，但改为打印整轮 60,000 个样本的加权平均 MSE，并额外记录逐轮结果。这使不同轮次的损失更容易比较，也使报告中的数值可由 CSV 复核。

最终运行结果见图 5。控制台显示最后一轮平均 MSE 为 `0.004986`，20 轮共训练 `306.03 s`，随后正常保存日志和图片；关闭 Matplotlib 结果窗口后，PyCharm 输出“进程已结束，退出代码为 0”。

<img width="1387" height="818" alt="image" src="https://github.com/user-attachments/assets/f1cb12f5-d057-404b-b5e8-efb386b9aed7" />


*图 5　
### 4.5 可视化原始图像与重建图像

可视化前调用 `model.eval()`，并在 `torch.no_grad()` 上下文中推理，关闭训练模式并避免计算梯度。重建结果先移回 CPU，再恢复为 `[B, 1, 28, 28]`。画布由 2 行 5 列子图组成：上行为原始图像，下行为对应重建图像。

```python
def visualize_reconstruction(trained_model, images, rows=ROWS):
    """Plot originals above their reconstructions and return the figure."""
    was_training = trained_model.training
    trained_model.eval()
    flat_images = images.to(device).view(images.size(0), -1)

    with torch.no_grad():
        reconstructions = trained_model(flat_images)

    flat_images = flat_images.cpu()
    reconstructions = reconstructions.cpu()
    reconstructions = reconstructions.view(
        reconstructions.size(0), 1, 28, 28
    )

    figure = plt.figure(figsize=(15, 5))
    for i in range(rows):
        plt.subplot(2, rows, i + 1)
        plt.imshow(flat_images[i].reshape(28, 28), cmap="gray")
        plt.axis("off")
        if i == 0:
            plt.title("Original", fontsize=11)

        plt.subplot(2, rows, rows + i + 1)
        plt.imshow(reconstructions[i].reshape(28, 28), cmap="gray")
        plt.axis("off")
        if i == 0:
            plt.title("Reconstructed", fontsize=11)

    figure.suptitle(
        "MNIST Autoencoder: Original (top) and Reconstructed (bottom)",
        fontsize=15,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    trained_model.train(was_training)
    return figure
```

脚本从训练加载器中取出一个批次，调用可视化函数，先用 `figure.savefig()` 保存高清图片，再通过 `plt.show()` 打开交互窗口。

```python
images, _ = next(iter(train_loader))
figure = visualize_reconstruction(model, images, rows=ROWS)
figure.savefig(
    PROJECT_DIR / "results" / "reconstruction.png",
    dpi=200,
    bbox_inches="tight",
)
plt.show()
```

<img width="1502" height="571" alt="image" src="https://github.com/user-attachments/assets/82e63e3b-13bf-48c9-9eac-ad10ac3dc673" />


*图 6

<img width="1502" height="571" alt="image" src="https://github.com/user-attachments/assets/f4af9d5a-6a74-4c06-8177-3cb2b23da26e" />

*图 7　真实 Matplotlib 窗口截图：上方为原始数字 3、1、8、8、4，下方为同一批图像的模型重建结果。*

程序另保存了一份不带窗口边框的高清结果：<img width="2729" height="990" alt="image" src="https://github.com/user-attachments/assets/93e30345-4de3-4005-874d-b3c146219dc5" />

## 五、实验结果与分析

### 5.1 训练结果

下表数据直接来自本次运行生成的 [`results/training_log.csv`](results/training_log.csv)。

| 指标 | 实际结果 |
|---|---:|
| 训练轮数 | 20 |
| 每轮批次数 | 938（最后一轮批次大小 32） |
| 第 1 轮平均 MSE | 0.037739 |
| 第 20 轮平均 MSE | 0.004986 |
| MSE 相对下降 | 约 86.79% |
| 20 轮累计训练时间 | 306.03 s |
| 运行状态 | 退出代码 0 |

<details>
<summary>展开查看 20 轮完整损失与耗时记录</summary>

| Epoch | Average MSE | Time (s) |
|---:|---:|---:|
| 01 | 0.037739 | 17.67 |
| 02 | 0.016389 | 15.90 |
| 03 | 0.012524 | 12.47 |
| 04 | 0.010573 | 12.46 |
| 05 | 0.009227 | 12.62 |
| 06 | 0.008383 | 12.89 |
| 07 | 0.007722 | 13.14 |
| 08 | 0.007218 | 15.86 |
| 09 | 0.006813 | 18.36 |
| 10 | 0.006509 | 20.23 |
| 11 | 0.006249 | 13.81 |
| 12 | 0.006019 | 14.92 |
| 13 | 0.005816 | 20.60 |
| 14 | 0.005648 | 17.02 |
| 15 | 0.005512 | 17.90 |
| 16 | 0.005364 | 14.15 |
| 17 | 0.005252 | 12.27 |
| 18 | 0.005150 | 12.12 |
| 19 | 0.005063 | 13.10 |
| 20 | 0.004986 | 18.56 |

</details>

训练损失单调下降。前两轮从 `0.037739` 快速下降至 `0.016389`，说明网络很快学到了数字的整体亮度和粗轮廓；随后下降速度逐渐放缓，最后几轮仅从约 `0.00515` 降至 `0.00499`，已接近该结构和训练设置下的收敛阶段。CPU 上每轮耗时在 `12.12 s` 到 `20.60 s` 之间波动，属于系统调度和 CPU 状态造成的正常差异。

### 5.2 重建图像分析

图 7 中，上、下两行的数字类别和主要形态逐列对应：

- 数字 3 的上下两处弯曲和中间连接位置得到保留，重建后笔画边缘更平滑。
- 数字 1 的细长主笔画和倾斜方向一致，细笔画有轻微变宽和模糊。
- 两个数字 8 的主要闭合环结构均可辨认，但局部孔洞边界和小笔画不如原图清晰。
- 数字 4 的竖笔画、横笔画和整体骨架得到保留，尖角处有平滑化现象。

这些结果说明 64 维隐向量已经保留了重建数字类别与轮廓所需的关键信息。重建图仍比原图模糊，主要原因有三点：

1. **信息瓶颈**：784 维输入压缩到 64 维，只能保留有限信息，细小笔画和锐利边缘会被舍弃。
2. **MSE 的平均化倾向**：平方误差会惩罚较大的像素偏差，模型在不确定边缘位置时倾向于输出多个可能位置的加权平均，因此轮廓被平滑。
3. **全连接网络与逐像素损失**：全连接层没有显式利用二维局部邻接关系；损失函数只比较对应像素，不直接优化人眼感知质量或分类置信度。因此重建图可能出现轻微模糊，但仍能保持语义和结构。

### 5.3 与参考代码的一致性

本实验保留了参考代码的核心设定：`784→128→64→128→784` 的全连接结构、隐藏层 ReLU、输出层 Sigmoid、MSELoss、Adam（`lr=1e-3`）、批大小 64、20 个 epoch、MNIST 训练集，以及上下两行各 5 张图的可视化方式。为保证实验可复现和便于核查，仅增加了以下工程化记录：

- 固定随机种子 42，并显式选择 CPU/GPU；
- 记录整轮平均 MSE、每轮耗时和总耗时；
- 自动保存训练日志和高清重建图；
- 在 `plt.show()` 前保存图片，确保交互窗口关闭后结果文件仍然存在。

## 六、实验结论

本实验在 PyCharm 中真实完成了基于全连接自编码器的 MNIST 图像重建。模型将 784 维图像压缩到 64 维，再重建到 784 维；经过 20 轮训练，平均 MSE 从 `0.037739` 降至 `0.004986`，相对下降约 `86.79%`，训练过程正常结束。可视化结果表明，模型能够恢复数字的整体形状、笔画方向和可辨认轮廓，但重建图存在边缘平滑和细节缺失。实验验证了自编码器能够通过重建任务学习输入的低维表示，也体现了信息瓶颈和 MSE 像素损失对重建质量的影响。

