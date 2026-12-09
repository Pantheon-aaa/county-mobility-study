# Harvey-FGLS、AdaBoost 与加权残差方差

使用同一批美国 2,962 县、49 州的 12 项县域特征。逐州留出时，每次用其余 48 州训练。另按项目原划分用 32 州训练、17 州测试（954 县）。预测模型使用共同截距，中心化、标准化与选参均在相应训练折内完成。

| 模型 | 49 轮留一州 MAE | 49 轮加权残差方差 | 固定 17 州加权残差方差 |
|---|---:|---:|---:|
| OLS | 2.269 | 8.073 | 5.404 |
| Lasso | 2.264 | 8.054 | 5.572 |
| Ridge | 2.269 | 8.022 | 5.523 |
| PCR | 2.270 | 8.075 | 5.458 |
| Harvey-FGLS | 2.295 | 7.970 | 5.628 |
| AdaBoost | 2.170 | 7.172 | 5.813 |

MAE 按县等权，单位为收入排名点。加权残差方差为 `sum(w * (e - weighted_mean(e))**2) / sum(w)`，单位为排名点平方。每折用训练州的 OLS 拟合 Harvey 方差模型，再用测试县的 OLS 拟合排名与排名标准误给出逆方差权重。所有模型共用同一权重，测试县的排名标准误仅用于评分。MAE 差值区间对州做 30,000 次配对重抽样。

含州截距的样本内同方差检验在 Harvey 加权前后分别为 F(2, 48) = 15.47 和 0.17，复检 p = 0.847。好友占比每高 5 个百分点，加权回归中成年收入排名高 0.982 点（州聚类 95% 区间 [0.777, 1.188]）。[样本内诊断](results/fgls_diagnostics.csv) · [回归留州指标](results/regression_forecast_metrics.csv)

AdaBoost 先在训练州内筛选候选，再用按州四折验证的 MAE 选参。扩界阶段在入选配置附近比较深度 8 和最多 160 轮。49 轮留州中，AdaBoost 相对 Lasso 的 MAE 差为 −0.094，95% 区间 [−0.1863, +0.0005]。固定留出 17 州时，差值为 −0.010，区间 [−0.195, +0.148]。[完整指标和区间](results/weighted_metrics.csv) · [各折入选参数](results/ada_tuned_parameters.csv) · [扩界验证分数](results/ada_tuned_cv_scores.csv)

## 从冻结预测复算

从仓库根目录运行。实验使用 Python 3.13.12、NumPy 2.4.4、pandas 3.0.2、SciPy 1.18.0、scikit-learn 1.9.0、statsmodels 0.14.6、threadpoolctl 3.6.0。依赖见 [refine/requirements.txt](../../requirements.txt)。

```bash
python refine/experiments/weighted_models/compute_weighted_variance.py --ada-predictions refine/experiments/weighted_models/results/predictions/ada --fgls-predictions refine/experiments/weighted_models/results/predictions/fgls --output experiment-runs/replay
```

脚本读取 [精修版分析样本与基础模型预测](../../结果)，重跑 PCR 和评分权重，生成两种划分的逐县评分表及指标。

## 从训练重跑

```bash
python refine/experiments/weighted_models/reproduce_harvey_fgls.py --output experiment-runs/fgls
python refine/experiments/weighted_models/tune_adaboost.py --output experiment-runs/ada-base --workers 4
python refine/experiments/weighted_models/extend_adaboost.py --base-output experiment-runs/ada-base --output experiment-runs/ada --workers 4
python refine/experiments/weighted_models/compute_weighted_variance.py --ada-predictions experiment-runs/ada --fgls-predictions experiment-runs/fgls --output experiment-runs/scored
```

AdaBoost 重调需数分钟，耗时随处理器而变。
