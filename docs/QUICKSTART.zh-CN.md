# 在 CPU 上运行 CTGTRec

CTGTRec 用用户的历史交互和物品的图像、文本特征生成推荐，并根据物品在近期训练记录中所占份额的变化调整排序。

这个示例从生成数据开始，直到为每个用户导出 20 个推荐物品。安装好依赖后即可离线运行，无需显卡或真实数据集。

## 1. 准备环境

使用 Python 3.12。在终端中进入仓库根目录，创建独立环境。

```bash
git clone https://github.com/ConnorLuis/CTGTRec.git
cd CTGTRec
python -m venv .venv
```

Windows PowerShell 使用 `.\.venv\Scripts\Activate.ps1` 激活环境，Linux 使用 `source .venv/bin/activate`。如果电脑上已有适用的独立环境，可以直接使用它。

## 2. 跑一次推荐

```bash
python -m pip install -r requirements-ci.txt
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m examples.cpu_demo
```

程序生成 8 个用户、32 个物品和 64 条交互记录。每个用户最早的 6 条交互用于训练，倒数第 2 条用于验证，最后 1 条用于测试。模型只用训练记录构建时间图并计算物品趋势。

三个随机种子各训练两轮。看到 `CPU demo complete: 3 seeds on synthetic data.` 即表示流程完成。终端最后两行显示指标和推荐列表的路径。

## 3. 读懂结果

每次运行会在 `results/` 下新建一个以 `cpu-demo-` 开头的目录。也可以用 `python -m examples.cpu_demo --output results/my-run` 指定一个尚不存在的目录。

| 相对路径 | 可以检查什么 |
| --- | --- |
| `data/synthetic/synthetic_temporal.inter` | `x_label` 为 0、1、2 的记录分别有 48、8、8 条 |
| `data/synthetic/continuous_time_adj/ct_adj_manifest.json` | 48 条训练交互对应 48 对用户和物品，双向邻接矩阵有 96 个非零项 |
| `rankings/` | 每个种子生成一个制表符分隔的文件，`id` 为用户编号，`top_0` 为排名第一的物品 |
| `results/ctgtrec/synthetic/combo_000/summary.json` | 各种子的最佳验证轮次、验证和测试指标，以及跨种子的均值和样本标准差 |

可以手工检查用户 0。该用户训练时看过物品 0 到 5，因此这六个编号都应从推荐列表中排除。测试目标是物品 7。如果它出现在前 10 名，该用户的 Recall@10 就是 1，反之为 0。八个用户的平均值就是这个种子的 Recall@10。

合成数据仅用于检查程序。复现论文需要另行准备[真实数据集](../data/README.md)，按[预处理说明](../preprocessing/README.md)建图，再运行[完整实验](RUNNING.md)。

## 4. 遇到问题

- 如果提示找不到 `examples.cpu_demo`，请确认当前目录包含 `src/` 和 `examples/`，并使用上面的 `python -m` 命令。
- 如果指定的目录已经存在，请换一个新目录，或省略 `--output` 让程序自动命名。
- 如果提示某个用户没有可抽样的负例，请检查该用户是否已看过训练集中的所有物品。验证集和测试集的记录不能加入训练以凑足负例。

用 `python -m pytest` 运行测试。报告问题时请提供运行命令、版本和脱敏后的报错，详见[贡献指南](../CONTRIBUTING.md)。

[返回项目首页](../README.md)
