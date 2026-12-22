# scikit-learn（sklearn）Cheatsheet

覆盖常用工作流、预处理、建模、评估、调参与模型保存。示例以现代 scikit-learn API 为准；按任务替换模型、指标和数据列。

## 1. 标准工作流

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

X = df.drop(columns="target")
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000)),
])
model.fit(X_train, y_train)
pred = model.predict(X_test)
print(classification_report(y_test, pred))
```

**原则：** 先拆分数据，再仅用训练集拟合预处理和模型；测试集只用于最终评估。用 Pipeline 防止数据泄漏。

## 2. 数据拆分

```python
from sklearn.model_selection import train_test_split

# 分类：分层抽样保持类别比例
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 回归：通常不设置 stratify
```

常用交叉验证器：

```python
from sklearn.model_selection import (
    KFold, StratifiedKFold, GroupKFold, TimeSeriesSplit,
    cross_val_score, cross_validate
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro")
print(scores.mean(), scores.std())
```

- 同一用户/病人/设备有多条记录：考虑 `GroupKFold`，按组传递 `groups=`。
- 时间序列：用 `TimeSeriesSplit`，不要随机打乱未来与过去。
- 小样本分类：用分层交叉验证。

## 3. 预处理

### 数值与类别列分开处理

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

numeric_features = ["age", "income"]
categorical_features = ["city", "plan"]

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocess = ColumnTransformer([
    ("num", numeric_pipe, numeric_features),
    ("cat", categorical_pipe, categorical_features),
])
```

### 常见转换器

| 目的 | 常用工具 | 提示 |
|---|---|---|
| 缺失值填补 | `SimpleImputer` | 数值常用 median，类别常用 most_frequent |
| 标准化 | `StandardScaler` | 线性模型、SVM、KNN、神经网络常受益 |
| 归一到区间 | `MinMaxScaler` | 对异常值较敏感 |
| 稳健缩放 | `RobustScaler` | 异常值较多时可考虑 |
| 类别独热 | `OneHotEncoder` | `handle_unknown="ignore"` 可处理新类别 |
| 类别序数编码 | `OrdinalEncoder` | 仅类别存在明确顺序时使用 |
| 多项式特征 | `PolynomialFeatures` | 控制阶数，避免特征爆炸 |
| 特征选择 | `SelectKBest`, `RFE` | 应放进 Pipeline，在交叉验证内拟合 |

## 4. 常见模型

### 分类

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

models = {
    "logistic": LogisticRegression(max_iter=1000),
    "random_forest": RandomForestClassifier(n_estimators=300, random_state=42),
    "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=42),
    "svm": SVC(),
    "knn": KNeighborsClassifier(),
}
```

### 回归

```python
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.svm import SVR

models = {
    "ridge": Ridge(),
    "lasso": Lasso(),
    "random_forest": RandomForestRegressor(n_estimators=300, random_state=42),
    "hist_gradient_boosting": HistGradientBoostingRegressor(random_state=42),
    "svr": SVR(),
}
```

树模型通常不要求标准化；线性模型、SVM、KNN 通常需要。不同模型各有适用条件，先建立简单基线，再比较交叉验证结果。

## 5. 评估指标

### 分类

```python
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, classification_report
)

pred = model.predict(X_test)
print(classification_report(y_test, pred))
print(confusion_matrix(y_test, pred))
```

| 指标 | 用途 / 注意 |
|---|---|
| Accuracy | 类别均衡时直观；不均衡时可能误导 |
| Precision | 关注预测为正的样本里有多少真阳性 |
| Recall | 关注实际正样本被找回的比例 |
| F1 | Precision 与 Recall 的调和平均 |
| ROC-AUC | 基于排序的总体区分能力；需概率或分数 |
| Average Precision | 常用于不平衡分类的 PR 曲线汇总 |
| Balanced accuracy | 各类别召回率的平均 |

多分类时可显式指定 `average="macro"`、`"weighted"` 或 `"micro"`。AUC 示例：

```python
proba = model.predict_proba(X_test)[:, 1]
print(roc_auc_score(y_test, proba))
```

### 回归

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

pred = model.predict(X_test)
print("MAE", mean_absolute_error(y_test, pred))
print("RMSE", np.sqrt(mean_squared_error(y_test, pred)))
print("R²", r2_score(y_test, pred))
```

MAE 易解释且对极端误差相对稳健；RMSE 对大误差惩罚更强；R² 不是误差百分比，且可为负数。

## 6. 交叉验证与多指标评估

```python
from sklearn.model_selection import cross_validate

result = cross_validate(
    model, X_train, y_train,
    cv=cv,
    scoring={"f1": "f1_macro", "accuracy": "accuracy"},
    return_train_score=True,
    n_jobs=-1,
)
print(result["test_f1"].mean(), result["test_f1"].std())
```

常用 scorer 名称：`accuracy`、`balanced_accuracy`、`precision`、`recall`、`f1`、`f1_macro`、`roc_auc`、`neg_mean_absolute_error`、`neg_root_mean_squared_error`、`r2`。损失类 scorer 前缀 `neg_` 是因为 sklearn 统一按“越大越好”选择。

## 7. 超参数搜索

```python
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier

pipe = Pipeline([
    ("prep", preprocess),
    ("model", RandomForestClassifier(random_state=42)),
])
param_grid = {
    "model__n_estimators": [200, 500],
    "model__max_depth": [None, 10, 20],
    "model__min_samples_leaf": [1, 3, 5],
}
search = GridSearchCV(
    pipe, param_grid, cv=cv, scoring="f1_macro", n_jobs=-1, refit=True
)
search.fit(X_train, y_train)
print(search.best_params_, search.best_score_)
best_model = search.best_estimator_
```

- 参数名使用 `步骤名__参数名` 双下划线语法。
- 网格较大时用 `RandomizedSearchCV`，或逐步缩小搜索范围。
- 搜索只在训练集上进行；测试集不得参与调参。
- 数据量大或流程复杂时可考虑 successive halving（如 `HalvingRandomSearchCV`，需按当前版本文档启用）。

## 8. 类别不平衡与阈值

- 先检查分层拆分和适当指标，如 `f1_macro`、`average_precision`、`balanced_accuracy`。
- 可尝试 `class_weight="balanced"`（支持该参数的估计器）。
- 不要只看准确率；根据漏报和误报代价选择指标与决策阈值。
- 二分类默认阈值常为 0.5，但并非总是最佳；阈值应在训练/验证数据上选择，不能用最终测试集调阈值。

## 9. 常见预测接口

```python
model.fit(X_train, y_train)
model.predict(X_new)                  # 类别标签或回归值
model.predict_proba(X_new)             # 概率；并非所有模型支持
model.decision_function(X_new)          # 决策分数；部分分类器支持
model.score(X_test, y_test)             # 默认分数，含义依估计器而异
```

## 10. 保存与加载

```python
import joblib

joblib.dump(best_model, "model.joblib")
loaded_model = joblib.load("model.joblib")
new_predictions = loaded_model.predict(X_new)
```

只加载可信来源的 pickle/joblib 文件；加载时可能执行任意代码。保存完整 Pipeline，并记录 Python、scikit-learn、依赖版本及训练数据/特征定义。跨版本加载不保证兼容。

## 11. 常见陷阱

- **数据泄漏：** 在拆分前对全量数据 `fit` 标准化、填补、编码或特征选择。改用 Pipeline，并在训练折内拟合。
- **测试集反复试错：** 会使测试分数变成间接调参结果。保留最终测试集，仅做一次最终评估。
- **类别列未编码：** 大多数 sklearn 估计器要求数值输入；用 `OneHotEncoder` 等转换器。
- **训练与推理列不一致：** 使用 DataFrame 列名和 `ColumnTransformer`，保持输入 schema 一致。
- **稀疏矩阵问题：** `OneHotEncoder` 默认可输出稀疏矩阵；部分转换器/估计器对稀疏输入有限制，按文档选择 `sparse_output` 或兼容模型。
- **误用 `score()`：** 分类通常是 accuracy，回归通常是 R²；明确调用所需指标。
- **随机结果漂移：** 在拆分器和随机模型中固定 `random_state` 便于复现，但并不能保证所有硬件和版本完全一致。

## 12. 推荐实践

1. 从简单基线开始，记录数据切分、指标和随机种子。
2. 在训练集内完成预处理、特征选择与调参；优先使用 Pipeline/ColumnTransformer。
3. 依任务目标选指标，类别不平衡时不要只看 accuracy。
4. 使用合适的交叉验证策略：分层、分组或时间序列拆分。
5. 用交叉验证选择模型，最后用保留测试集评估一次。
6. 保存完整 Pipeline，并记录特征 schema、依赖版本和评估结果。
7. 生产环境监测输入分布、缺失率、预测表现与数据漂移；定期重新评估。

## 13. 快速命令表

| 需求 | API |
|---|---|
| 切分数据 | `train_test_split` |
| 交叉验证拆分 | `KFold` / `StratifiedKFold` / `GroupKFold` / `TimeSeriesSplit` |
| 串联处理与模型 | `Pipeline` |
| 分列预处理 | `ColumnTransformer` |
| 交叉验证评分 | `cross_val_score` / `cross_validate` |
| 网格调参 | `GridSearchCV` |
| 随机调参 | `RandomizedSearchCV` |
| 分类报告 | `classification_report` |
| 混淆矩阵 | `confusion_matrix` |
| 特征重要性 | `feature_importances_`（部分树模型）/ `coef_`（线性模型） |
| 模型持久化 | `joblib.dump` / `joblib.load` |

> 具体参数与 API 可能随 scikit-learn 版本变化；遇到版本差异时以当前安装版本的官方文档为准。