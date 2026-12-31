# 数学建模-记录仓库

本仓库存放数学建模练习文件、比赛文件及相关知识点

本仓库主要维护者：[coder-xmtx](https://github.com/coder-xmtx)

## 📁 文件列表

- Competition Questions
  - 2021
    - 数学建模国赛 C 题 `CUMCM-C`
  - 2025
    - GDUT 校赛 `GDUT`
    - 华数杯 C 题 `ChinaMCM-C`
    - 数学建模国赛 C 题 `CUMCM-C`
    - 大湾区金融数学建模竞赛 `GBA-FMM`
- Models
  - 评价类模型 `Evaluation`
    - 总述与代码使用说明 `README.md`
    - 层次分析法(AHP)：`AHP.md` + `ahp.py`
    - 优劣解距离法(TOPSIS)：`TOPSIS.md` + `topsis.py`
    - 熵权法：`EntropyWeight.md` + `entropy_weight.py`
    - 组合评价实战：`Combined.md` + `combined.py`
  - 优化类模型
    - 粒子群算法(PSO)
    - 贪心算法
  - 预测类模型
    - 高斯回归过程
    - BP 神经网络
  - 聚类模型
    - K-means 聚类（待补充）
  - 微分方程模型
    - Lotka-Volterra 竞争模型（待补充）

## 注意事项

本仓库使用 [uv](https://docs.astral.sh/uv/) 管理 Python 环境与依赖，配置见 `pyproject.toml`。

使用 [Ruff](https://docs.astral.sh/ruff/) 做格式与静态检查：

```bash
uv run ruff check "Models/Evaluation"
uv run ruff format --check "Models/Evaluation"
```

## ✍️ 写在最后

> 找出问题的答案是一件很棒的事。但我觉得，在困惑中持续寻找答案的每一天才是人生原本的模样。 <br/>
> -- 青山美智子
