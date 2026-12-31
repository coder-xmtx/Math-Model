# 评价类模型（Evaluation）

> 评价类模型要解决的问题是：在给定若干**评价方案（对象）**和**评价目标**的前提下，通过若干**评价指标**对方案进行量化打分、排序或择优。

本目录把每种方法的笔记和对应 Python 代码放在一起：

| 方法 | 说明 | Python 代码 |
| ---- | ---- | ---- |
| 层次分析法（AHP） | 两两比较求主观权重 | [AHP.md](AHP.md) / [ahp.py](ahp.py) |
| 优劣解距离法（TOPSIS） | 按与正、负理想解的距离排序 | [TOPSIS.md](TOPSIS.md) / [topsis.py](topsis.py) |
| 熵权法 | 按数据离散程度求客观权重 | [EntropyWeight.md](EntropyWeight.md) / [entropy_weight.py](entropy_weight.py) |
| 组合评价 | AHP + 熵权法 + TOPSIS 综合案例 | [Combined.md](Combined.md) / [combined.py](combined.py) |
| 通用工具 | 指标正向化、标准化、排名 | [indicators.py](indicators.py) |
| 自检测试 | 校验文档例题与边界情况 | [test_models.py](test_models.py) |

## 1. 评价问题的三个基本要素

1. **评价目标**：要回答的核心问题，例如“选择哪所学校”“哪个方案综合表现最好”。
2. **评价方案（评价对象）**：参与比较的候选对象，例如“华工 / 广工”“杭州 / 桂林 / 张家界”。
3. **评价指标（准则）**：衡量方案优劣的维度，例如“学科实力”“景色”“费用”。

### 1.1 例子：高考后的学校选择

> [!example] 选择华工还是广工
> - **评价目标**：选择一所更适合自己的学校
> - **达成目标的方案**：华南理工大学（华工）、广东工业大学（广工）
> - **评价指标**：学科实力、校园景色、男女比例、就业前景、生活成本等

| 指标     | 指标类型                 | 指标权重 | 华工 | 广工 |
| -------- | ------------------------ | -------- | ---- | ---- |
| 学科实力 | 极大型                   |          |      |      |
| 校园景色 | 极大型                   |          |      |      |
| 男女比例 | 中间型 / 区间型（看偏好） |          |      |      |
| 就业前景 | 极大型                   |          |      |      |
| 生活成本 | 极小型                   |          |      |      |

上表只是一个**评价模板**：指标权重、各方案在指标下的得分，往往不是直接给出的，需要后续模型来确定或计算。

## 2. 指标类型

不同指标的量纲（单位）和变化方向往往不同。在套用模型前，先判断每个指标属于哪种类型：

| 指标类型 | 别名 | 含义 | 常见例子 |
| -------- | ---- | ---- | -------- |
| **极大型** | 效益型 | 数值越大越好 | 成绩、利润、满意度、就业率 |
| **极小型** | 成本型 | 数值越小越好 | 违纪次数、成本、污染物排放 |
| **中间型** | 望目型、适中型 | 越接近某个最佳值越好 | pH 值（最佳 7）、目标温度 |
| **区间型** | 望区间型 | 落在某个区间内最好 | 体温（36~37℃）、血压范围 |

> [!warning] 注意
> - 指标类型判断错误，评价结果会直接反向，所以这一步要在计算前完成。
> - TOPSIS、熵权法等模型通常要求所有指标都是**极大型**，因此需要先做**正向化**，方法见 [TOPSIS.md](TOPSIS.md)，代码见 [indicators.py](indicators.py)。

## 3. 评价类模型的一般流程

1. **明确目标与方案**：确定评价对象和评价目的。
2. **建立指标体系**：选择指标，说明每个指标的含义、类型和单位。
3. **数据预处理**：正向化（统一为极大型）→ 标准化 / 非负化（消除量纲影响）。
4. **确定权重**：
   - 主观赋权：如层次分析法（AHP），依赖专家或决策者的经验；
   - 客观赋权：如熵权法，依赖数据本身的离散程度；
   - 组合赋权：将主观权重和客观权重按一定比例结合。
5. **综合评价**：如 TOPSIS、加权求和、模糊综合评价等，得到得分与排名。
6. **结果分析与检验**：检查一致性、权重敏感性、异常值与结论的合理性。

> [!tip] 两个容易混淆的点
> - **正向化**只统一指标的变化方向（都变成越大越好），不消除量纲；
> - **标准化**用来消除量纲和数量级差异，但不会改变指标的好坏方向，所以通常先正向化再标准化。

## 4. 常用评价模型对比

| 模型 | 主要作用 | 数据前提 | 优点 | 局限 |
| ---- | -------- | -------- | ---- | ---- |
| **层次分析法（AHP）** | 求主观权重；也可用于方案局部打分 | 无定量数据，能对指标两两比较重要性 | 系统化，能把定性经验量化 | 主观性较强；指标多时判断矩阵一致性差 |
| **熵权法** | 求客观权重 | 有样本 × 指标的定量数据，且已正向化 | 客观、计算简单，反映数据区分度 | 只看数据离散程度，可能违背常识；受样本和指标增减影响 |
| **TOPSIS（优劣解距离法）** | 对方案进行综合排序 | 有方案 × 指标的定量数据，已正向化 | 充分利用原始数据，结果直观 | 本身不产生权重；对权重、标准化和方案增减敏感 |
| 模糊综合评价法（拓展） | 处理模糊评语、等级评价 | 隶属函数、模糊关系矩阵 | 适合“优 / 良 / 中 / 差”等定性评价 | 隶属函数和权重设定主观；计算较繁 |
| 灰色关联分析法（拓展） | 比较序列之间的关联程度 | 小样本、信息不完全的序列数据 | 对样本量要求低 | 分辨系数等参数需设定，解释需谨慎 |

> 本目录已经整理了 AHP、TOPSIS、熵权法三种模型及对应 Python 实现；模糊综合评价法和灰色关联分析法作为拓展方向列出，后续需要时再补充。

## 5. 如何选择模型

- **没有定量数据，需要把专家经验转成权重** → 层次分析法（[AHP.md](AHP.md)）
- **有数据，想按数据本身的差异程度客观定权** → 熵权法（[EntropyWeight.md](EntropyWeight.md)）
- **有原始数据，想得到综合得分和排序** → TOPSIS（[TOPSIS.md](TOPSIS.md)）
- **既有主观经验又有数据** → 组合赋权 + TOPSIS（[Combined.md](Combined.md)）
- **评价结果是等级、模糊描述** → 模糊综合评价法
- **样本量小、信息不完全，研究序列关联** → 灰色关联分析法

## 6. 目录结构

```text
Models/Evaluation/
├── README.md            # 本文件：总述与使用说明
├── AHP.md               # 层次分析法笔记
├── ahp.py               # 层次分析法代码
├── TOPSIS.md            # TOPSIS 笔记
├── topsis.py            # TOPSIS 代码
├── EntropyWeight.md     # 熵权法笔记
├── entropy_weight.py    # 熵权法代码
├── Combined.md          # 组合评价案例
├── combined.py          # 组合评价代码
├── indicators.py        # 共用指标预处理工具
└── test_models.py       # unittest 自检测试
```

## 7. Python 代码使用

### 7.1 依赖与运行

依赖在仓库根目录通过 `uv add numpy pandas` 添加；代码使用 NumPy 计算，Pandas 仅用于打印表格。**在仓库根目录**执行：

```bash
uv run python "Models/Evaluation/ahp.py"
uv run python "Models/Evaluation/topsis.py"
uv run python "Models/Evaluation/entropy_weight.py"
uv run python "Models/Evaluation/combined.py"
uv run python "Models/Evaluation/test_models.py"
```

每个脚本输出的数值都与对应笔记中的例题表格一致。`indicators.py` 也可以单独运行查看正向化示例：

```bash
uv run python "Models/Evaluation/indicators.py"
```

### 7.2 数据约定

- 决策矩阵 `X` 为二维数组，**行 = 方案/样本，列 = 指标**；
- `a_ij` 表示方案 `i` 在指标 `j` 上的取值；
- 权重向量长度等于指标数且非负；TOPSIS 会把传入权重归一化到和为 1，不传时为等权。

### 7.3 常用 API

```python
from indicators import positive_transform

# 极小型、中间型、区间型指标正向化
positive_transform([2, 1, 0], "cost")  # -> [0, 1, 2]
positive_transform([6, 7, 8, 9], "target", best=7)  # -> [0.5, 1, 0.5, 0]
positive_transform([35.2, 35.8, 36.6, 37.1, 38.4], "interval", interval=(36, 37))
```

```python
import numpy as np
from ahp import compute_weights, consistency_test

A = np.array([[1, 2, 3], [1 / 2, 1, 2], [1 / 3, 1 / 2, 1]])
check = consistency_test(A)  # check.lambda_max / ci / ri / cr / passed
w = compute_weights(A, method="eigenvalue")  # 还支持 arithmetic / geometric
```

```python
from topsis import topsis

X = [[80, 90, 2], [90, 85, 1], [89, 80, 0]]
result = topsis(X, kinds=["benefit", "benefit", "cost"], weights=[0.4, 0.4, 0.2])
result.score  # 未归一化得分
result.normalized_score  # 归一化得分
result.rank  # 排名（1 为最好）
```

```python
import numpy as np
from entropy_weight import entropy_weight

X = np.array(
    [
        [80, 70, 60, 90],
        [90, 85, 80, 75],
        [89, 80, 82, 88],
        [70, 60, 75, 65],
    ]
)
result = entropy_weight(X)  # 输入需已正向化
result.weights  # 熵权
result.entropy  # 信息熵 e_j
result.divergence  # 信息效用值 o_j = 1 - e_j
result.probability_matrix  # 概率矩阵 P
```

各函数的完整参数说明见对应 `.py` 文件的函数文档字符串，或运行对应脚本查看示例输出。

### 7.4 Ruff 格式与静态检查

仓库根目录的 `pyproject.toml` 已配置 Ruff（`ruff` 位于 dev 依赖组）。在仓库根目录执行：

```bash
uv run ruff check "Models/Evaluation"
uv run ruff format --check "Models/Evaluation"
```

如需自动修复：

```bash
uv run ruff check --fix "Models/Evaluation"
uv run ruff format "Models/Evaluation"
```

### 7.5 自检测试

```bash
uv run python "Models/Evaluation/test_models.py"
```

测试覆盖：三种正向化公式与边界情况、AHP 一致性检验与权重、TOPSIS 例题得分、熵权法例题与特殊列处理、组合评价例题。

## 8. 常见误区

1. **不判断指标类型就直接标准化或套公式**：极小型指标没有正向化，会导致排名反向。
2. **把熵权法的权重视为指标的真实重要性**：熵权法只反映数据差异程度，可能给出与常识不符的权重，建议结合主观判断或组合赋权。
3. **AHP 判断矩阵不做一致性检验**：一致性不通过时必须修正判断矩阵，不能直接使用权重。
4. **忽略数据预处理和权重来源的说明**：论文或报告中应写清正向化方法、标准化方式、权重求法和检验结果，保证可复现。
