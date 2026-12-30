# 面向双目标 0-1 背包问题的递归自我改进

本仓库对应《深度学习》课程技术报告。策略网络由共享 Transformer 物品编码器、容量感知评分模块和指针解码器组成。训练集由程序逐轮生成，无需下载外部数据。

每轮教师为同一实例和偏好生成 16 条轨迹，按加权收益选出一条伪标签。学生从当前保留的参数出发进行监督学习。验证集平均超体积比（HVR）提升超过 1e-10 时，候选模型成为下一轮教师。否则恢复原模型及 Adam 状态。采样温度根据不重复解比例独立调整。动态规划提供验证和评价依据，不生成训练标签。

## 1. 直接核对报告结果

在仓库根目录运行以下命令。此路径只读取历史记录，无需 GPU 或 PyTorch。

```bash
python -m pip install numpy==2.1.3 pandas==2.2.3 matplotlib
python tools/report.py
python tools/plot.py
```

脚本检查主实验逐轮的教师来源、保留版本、温度传递及可由日志判断的接受决策，并从逐实例数据复算均值。输出在 `build/`，包括表4至表10的 CSV、图1数据和英文重绘图。中文原图见 [图1](results/figure1.png)。表8来自独立实验的汇总数据。历史记录不含权重和逐轮候选轨迹，完整的逐轨迹验证需按第2节重新运行。

| 报告 | 配置或数据 | 代码 |
|---|---|---|
| 第2章 | 物品编码、容量评分、指针解码 | [policy.py](main/policy.py) |
| 第3章 | 候选生成、伪标签、训练和回退 | [train.py](main/train.py)、[adaptive.py](main/adaptive.py) |
| 表1至表3 | 实例与训练配置、变体定义 | [problem.py](main/problem.py)、[config.json](main/config.json)、[run.py](main/run.py) |
| 表4、表5 | 贪心算法与四种策略网络 | [逐实例结果](results/main/per_instance.csv) |
| 表6、图1 | FrozenTeacher 与 RecursiveFixedTemp | [逐轮记录](results/main/rounds.csv) |
| 表7 | Full、RecursiveFixedTemp、NoCapacity、NoRollback | [汇总结果](results/main/summary.csv) |
| 表8 | 加权和、加权切比雪夫、混合规则 | [筛选规则](label_ablation/labels.py)、[开发集结果](results/labels.csv) |
| 表9、表10 | 候选数 4、8、16、32 和目标比例 0.4、0.6、0.8 | [训练成本](results/main/cost.csv)、[逐种子结果](results/main/per_seed.csv) |

## 2. 从头训练和验证

报告使用 Python 3.12.3、PyTorch 2.5.1+cu124、NumPy 2.1.3 和 RTX 3090。下列命令适用于 Linux 和兼容 CUDA 12.4 的 NVIDIA 环境。仅使用 CPU 时跳过单独安装 CUDA 版 PyTorch 的命令，将后续 cuda 替换为 cpu。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m unittest discover -s main -v
python -m unittest discover -s label_ablation -v
python main/run.py --device cpu --smoke --replay
```

快速测试使用缩小的网络、1 个种子和 2 轮训练。输出位于 main/runs/final10/smoke，不用于论文表格。两个实验目录各自包含其原始实现，请按上述方式分开执行测试。

### 主实验

```bash
python -u main/run.py --device cuda --stage all
```

默认使用 11 种配置，训练种子为 11、22、33、44、55。每次训练 10 轮，每轮 500 个含 20 件物品的实例，批量大小为 64，训练 5 个周期，共更新 40 次。验证集包含 100 个含 50 件物品的实例。测试集包含 20 件和 50 件实例各 200 个。验证与测试种子分别为 82741、82749613。

主入口为 main/run.py。可先运行 --stage core 完成 6 个核心配置，再运行 --stage all 补齐其余配置。相同环境和配置下可跳过已完成的训练。修改代码或环境后用 --out 指定新目录。不要同时向同一目录写入。结果归档为 main/runs/final10/results_all.zip，权重与原始轨迹留在对应运行目录。

### 表8的独立实验

```bash
python -u label_ablation/run_experiment.py --device cuda
```

三种规则均从头训练，使用种子 11、22、33。原实验代码中的 test 对应报告中筛选规则的独立开发集，种子为 12948031。保留原始实验的独立随机数流，避免与表7的测试结果混用。首次输出在 label_ablation/runs/experiment，重复运行时自动添加编号。后续命令按首次运行路径给出。

### 从新日志导出报告表格

```bash
python tools/report.py --main main/runs/final10/all --labels label_ablation/runs/experiment/results/summary.csv --out build/new
python tools/plot.py --dir build/new
```

### 验证教师传递与回退

```bash
python main/verify.py --run main/runs/final10/Full/11 --replay
```

回放时使用训练时的设备类型与软件环境。跨硬件、软件版本运行可能产生数值差异。每个 rXX 子目录包含 samples.npz、loss.csv、candidate.pt 和 decision.json。初始模型编号为 0。trace.csv 中 parent 为本轮训练的起始版本，teacher 为采样版本，active 为本轮保留版本，accepted 为决策。完整模型下一轮的 teacher 应等于本轮的 active。固定教师组的 teacher 始终为 0，求解网络仍逐轮训练。

## 3. 如何解读对照结果

| 标识 | 教师 | 训练温度 | 容量评分 | 验证回退 |
|---|---|---|---|---|
| FrozenTeacher | 初始模型 | 1 | 有 | 有 |
| RecursiveBase | 上轮保留模型 | 1 | 无 | 有 |
| RecursiveFixedTemp | 上轮保留模型 | 1 | 有 | 有 |
| Full | 上轮保留模型 | 自适应 | 有 | 有 |
| NoCapacity | 上轮保留模型 | 自适应 | 无 | 有 |
| NoRollback | 上轮保留模型 | 自适应 | 有 | 无 |

表6使用固定训练温度的配对实验，只有采样教师的更新方式不同。下表由随附记录计算。IGD 在每个实例上按精确前沿各目标的最大值归一化，越小越好。原始 CSV 存储原值，报告表格展示 IGD × 1000。先对实例求平均，再计算各训练种子的均值与样本标准差。相对降幅依据未舍入的均值计算。

| 解码 | 物品数 | 固定教师 | 固定温度递归 | IGD 降幅 |
|---|---:|---:|---:|---:|
| 确定性 | 20 | 32.795 | 21.919 | 33.16% |
| 确定性 | 50 | 15.429 | 12.701 | 17.68% |
| 多轨迹归档 | 20 | 20.023 | 2.114 | 89.44% |
| 多轨迹归档 | 50 | 15.053 | 3.730 | 75.22% |

Det 在 21 个偏好下分别生成一条确定性轨迹。ArchiveStaged8 每个偏好生成一条确定性轨迹和七条随机轨迹。候选去重并去除受支配点后，依次删除超体积贡献最小的点，最多保留 21 个点。推理时按剩余容量切换温度，见 [protocol.json](main/protocol.json)。

## 4. 结果来源与版本

results/main 保存原始主实验的 CSV，results/labels.csv 保存表8的历史汇总。results/original_manifest.json 记录当时的软件环境与源文件哈希，仅供追溯。整理版统一了主实验的默认配置，拆出质量评价模块，移除了历史实验入口，将固定温度递归组纳入 comparison.csv，并将筛选实验改为从头训练所有组。原始清单中的文件名和哈希不用于校验整理版。新训练会写出自己的 manifest.json。
