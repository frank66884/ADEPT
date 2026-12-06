# ADEPT：面向图推荐的自适应双路径演化与逐用户调节

[English](README.md)

ADEPT 是面向图推荐的自适应双路径演化框架，包含自适应子图粒度、双路径反应扩散与对比学习、逐用户校准的多信号推断。融合权重是通过验证集调节的全局权重。

方法细节、超参数与实验管理见[实现指南](docs/REPRODUCIBILITY.md)。

## 安装与数据

建议 Python 3.10，先安装适合本机 CPU/CUDA 的 PyTorch 2.1+，再运行：

```bash
make install
```

数据集来源于 [LLMRec](https://github.com/HKUDS/LLMRec) 和 [RLMRec](https://github.com/HKUDS/RLMRec)。

## 运行

```bash
make setup
# 按需修改 .env 中的 DATA_DIR、OUTPUT_DIR、CUDA_VISIBLE_DEVICES。
make full-adaptive CONFIG=configs/amazon.env
make eval CONFIG=configs/amazon.env
```

使用 `CONFIG` 选择 `configs/netflix.env`、`configs/steam.env` 或 `configs/amazon.env`。参数可直接通过 Make 命令覆盖，优先级为：**Make 参数 > 已导出的环境变量 > 数据集配置 > .env > 默认值**。

`full-adaptive` 执行完整训练流程，也可单独运行各阶段：

| 目标 | 功能 |
|---|---|
| `check-data` | 检查输入文件 |
| `train` | 训练检索器并导出用户排序 |
| `adaptive-labels` | 生成覆盖率伪标签 |
| `adaptive-controller` | 训练粒度控制器 |
| `adaptive-retrieved` | 预测个性化检索规模 |
| `graphs-adaptive` | 构建个性化子图 |
| `gnn-adaptive` | 训练排序器并评测选定模型 |
| `eval` | 评测已保存的模型 |
| `retrieved-mean` | 按训练伪标签均值构建固定规模检索集 |

例如，`make gnn-adaptive CONFIG=configs/steam.env` 运行排序器阶段。全部目标可通过 `make help` 查看。

多卡训练与续训：

```bash
make train-ddp CONFIG=configs/steam.env NPROC=2 CUDA_VISIBLE_DEVICES=0,1
make gnn-adaptive-ddp CONFIG=configs/steam.env NPROC=2 CUDA_VISIBLE_DEVICES=0,1
make gnn-adaptive CONFIG=configs/steam.env GNN_RESUME=1
```

输出统一保存到 `outputs/<dataset>/<EXP_NAME>/`。通过 `EXP_NAME` 区分实验；`SEED` 控制检索器、控制器和 SVD 初始化，`GNN_SEED` 控制排序器训练。更多设置见[实现指南](docs/REPRODUCIBILITY.md)。

## 实验配置

| 设置 | Netflix | Steam | Amazon-book |
|---|---:|---:|---:|
| 嵌入维度 | 128 | 384 | 384 |
| 演化步数 | 4 | 4 | 4 |
| 每步步长 `RDG_DT` | 0.5 | 2.0 | 2.0 |
| 对比损失权重 | 1.0 | 1.0 | 1.0 |
| 对比温度 | 0.2 | 0.1 | 0.1 |
| L2 系数 | 1e-5 | 1e-5 | 1e-5 |
| CF 权重 β | 0.03 | 0.02 | 0.17 |
| 语义权重 γ | 0.04 | 0.06 | 0.13 |
| 最大训练轮数 | 60 | 200 | 200 |
| 早停耐心值 | 5 | 5 | 5 |
| 边丢弃率 | 0.6 | 0.6 | 0.6 |

控制器隐藏层为 `[256,128]`，训练 50 轮、Adam 学习率 `3e-4`，覆盖阈值 `THETA=0.7`。推断时由控制器预测每个用户的检索规模。六项消融配置见[实现指南](docs/REPRODUCIBILITY.md#ablation-controls)。

`RDG_DT` 表示单步步长。模型使用用户与物品联合中心化 SVD 初始化，推断使用最终演化状态，并对三路信号分别进行逐用户 min-max 校准后排序候选物品。

## 可选的 LLM 特征生成

已有处理好特征时可跳过。准备 `item_attribute.csv` 后，可先检查提示词：

```bash
make augment CONFIG=configs/netflix.env ARGS="--dry-run"
# 在 .env 中填写 OPENAI_API_KEY 后生成特征：
make augment CONFIG=configs/netflix.env
```

电影提示词对应附录 A；游戏、图书可分别传 `ARGS="--domain games"`、`ARGS="--domain books"`。用户画像使用 GPT-4o-mini 生成，文本特征使用 `text-embedding-ada-002` 编码。

## 测试

```bash
make check
make smoke
make smoke-ddp
```

测试说明见 [VALIDATION.md](docs/VALIDATION.md)。项目采用 [MIT 许可证](LICENSE)，致谢与引用信息见 [NOTICE](NOTICE) 和 [CITATION.cff](CITATION.cff)。
