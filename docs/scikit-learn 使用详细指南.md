# scikit-learn 传统机器学习详细指南

本指南面向希望使用 Python 开展传统机器学习的初学者与实践者。内容涵盖 scikit-learn（常简称 sklearn）的安装、数据准备、预处理、模型训练、评估、调参、部署与最佳实践。

> 包名是 `scikit-learn`，Python 导入名是 `sklearn`。它主要提供经典机器学习算法、数据预处理、模型选择与评估工具，不是深度学习框架。

---

## 1. scikit-learn 适合做什么

常见用途包括：

- **分类**：判断邮件是否为垃圾邮件、客户是否会流失、图像属于哪个类别。
- **回归**：预测房价、需求量或其他连续数值。
- **聚类**：在没有标签时探索数据分组，如 K-means、DBSCAN。
- **降维**：压缩特征或探索结构，如 PCA。
- **预处理**：缺失值填补、标准化、编码、特征选择。
- **模型选择**：交叉验证、超参数搜索、指标计算。

scikit-learn 的设计围绕统一的估计器 API：

- `fit(X, y)`：从训练数据学习。
- `predict(X)`：输出预测类别或数值。
- `transform(X)`：转换特征。
- `fit_transform(X, y)`：在训练数据上拟合并转换。
- `predict_proba(X)`：分类模型可选，输出类别概率。

通常 `X` 是二维特征矩阵，形状为 `(样本数, 特征数)`；`y` 是目标，形状通常为 `(样本数,)`。

---

## 2. 安装与验证

在虚拟环境中安装，避免污染系统 Python：

```bash
python -m pip install -U scikit-learn pandas numpy matplotlib seaborn
```

使用 Conda 时也可以：

```bash
conda install -c conda-forge scikit-learn pandas numpy matplotlib seaborn
```

验证安装：

```bash
python -c "import sklearn; print(sklearn.__version__)"
```

正式项目应固定并记录依赖版本。可使用 `requirements.txt`，或在 `pyproject.toml` 中声明依赖；团队部署时同时记录 Python 版本和操作系统等运行环境信息。

---

## 3. 从数据到模型的标准流程

建议遵循如下流程：

1. 明确问题、预测目标和业务成功标准。
2. 检查数据来源、样本定义、标签质量和时间范围。
3. 划分训练集、验证集和测试集。
4. 在训练数据上拟合预处理与模型。
5. 使用交叉验证和验证集比较候选模型、调参。
6. 在最终测试集上只做一次无偏评估。
7. 检查错误案例、数据切片表现和部署假设。
8. 保存完整的预处理与模型流水线，并监控后续数据变化。

最重要的原则是：**测试集不能参与训练、预处理拟合、特征选择或调参。**

---

## 4. 准备数据与划分数据集

### 4.1 基本示例

```python
import pandas as pd
from sklearn.model_selection import train_test_split

# 假定目标列名为 target
X = df.drop(columns="target")
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,  # 分类任务中尽量保持各类别比例
)
```

`random_state` 固定随机种子，便于复现。分类数据类别比例不均时，使用 `stratify=y` 通常能让训练集和测试集保持相近的类别分布。

### 4.2 如何选划分策略

- 独立同分布的普通分类或回归：`train_test_split`。
- 分类交叉验证：`StratifiedKFold`，尽量保持每折的类别比例。
- 普通交叉验证：`KFold`。
- 同一患者、用户、设备等实体有多条记录：使用 `GroupKFold` 或相关分组拆分，确保同一组不同时出现在训练与验证中。
- 时间序列：按时间先后划分，使用 `TimeSeriesSplit` 等方法；不能随机打乱未来和过去。

数据泄漏常常来自拆分方式不符合真实使用场景。若生产中是预测未来，就应使用时间顺序验证；若生产中面对新用户，就应按用户分组验证。

---

## 5. 数据预处理

### 5.1 数值特征

常见操作包括缺失值填补和缩放：

- `SimpleImputer`：填补缺失值，例如中位数。
- `StandardScaler`：均值为 0、标准差为 1，常用于线性模型、SVM、KNN、PCA。
- `MinMaxScaler`：映射到指定区间，对异常值较敏感。
- `RobustScaler`：基于中位数和分位距，面对异常值时可考虑。

树模型通常不要求特征标准化，但仍需妥善处理缺失值。是否能原生处理 NaN 取决于具体估计器及版本，务必查阅对应模型文档。

### 5.2 类别特征

- `OneHotEncoder`：无序类别常用；未知类别可通过 `handle_unknown="ignore"` 处理。
- `OrdinalEncoder`：仅当类别确有顺序或模型适合该编码时使用。随意将无序类别映射为 0、1、2 会引入虚假的大小关系。

高基数类别（例如数万个用户 ID）需要谨慎处理。简单独热编码可能产生大量稀疏特征；应根据数据规模、模型和验证结果考虑其他编码方法，并确保编码过程不泄漏标签信息。

### 5.3 使用 ColumnTransformer 区分列类型

实际数据常同时包含数值和类别列。通过 `ColumnTransformer` 为不同列应用不同预处理：

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

numeric_features = ["age", "income"]
categorical_features = ["city", "plan"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features),
])
```

如果输入列名会变化或新增列，应在数据校验环节明确处理策略，避免模型默默使用错误的列。

---

## 6. Pipeline：防止数据泄漏的关键

不要在拆分数据前对全部数据执行 `fit_transform`。例如，在全体数据上计算均值和标准差会让测试集信息进入训练流程。

把预处理和模型放入 `Pipeline`：每个交叉验证折都会只在该折的训练部分拟合预处理器。

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

model = Pipeline([
    ("preprocess", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000)),
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

流水线还让训练与预测使用一致的预处理逻辑，减少部署时的偏差。调参时可以用参数名如 `classifier__C`、`preprocess__numeric__imputer__strategy`。

---

## 7. 常见传统机器学习模型

### 7.1 分类模型

- **LogisticRegression**：常用基线，训练较快、可解释性相对较好；注意特征缩放和正则化。
- **KNeighborsClassifier**：依据邻近样本分类；对尺度、噪声和高维数据敏感。
- **SVC**：适合中小规模数据的非线性分类；缩放重要，大数据量时训练可能较慢。
- **DecisionTreeClassifier**：易解释，可表达非线性关系；容易过拟合，应限制深度或叶节点样本数。
- **RandomForestClassifier**：稳健的树集成基线，通常无需标准化；模型较大，解释需谨慎。
- **HistGradientBoostingClassifier**：梯度提升树，常能取得强效果；关注类别特征和缺失值的具体支持情况。
- **Naive Bayes**：速度快，常用于文本分类等特定场景；其条件独立假设可能不符合真实数据。

### 7.2 回归模型

- **LinearRegression**：简单线性基线。
- **Ridge / Lasso / ElasticNet**：带正则化的线性模型；缩放特征通常很重要。
- **SVR**：可拟合非线性关系；需缩放，参数调优成本可能较高。
- **DecisionTreeRegressor / RandomForestRegressor**：适合非线性和特征交互，不要求标准化。
- **HistGradientBoostingRegressor**：常见的表格数据强基线之一。

先建立简单基线，再与复杂模型比较。模型选择应基于正确的验证方案与业务指标，而不是只看训练集表现。

---

## 8. 评估模型

### 8.1 分类指标

- **Accuracy（准确率）**：正确预测的比例；类别不平衡时可能有误导性。
- **Precision（精确率）**：预测为正的样本中实际为正的比例。
- **Recall（召回率）**：实际为正的样本中被找出的比例。
- **F1**：精确率与召回率的调和平均。
- **ROC-AUC**：衡量排序区分能力，通常使用概率或决策分数。
- **PR-AUC / Average Precision**：正类稀少时值得重点关注。
- **Log loss**：评估概率预测质量，对过度自信的错误惩罚较大。

```python
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score,
)

pred = model.predict(X_test)
print("accuracy:", accuracy_score(y_test, pred))
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred))

# 仅适用于模型支持 predict_proba 且是二分类的情况
proba = model.predict_proba(X_test)[:, 1]
print("ROC-AUC:", roc_auc_score(y_test, proba))
```

默认分类阈值往往是 0.5，但这不一定符合业务成本。阈值选择应在验证数据上根据误报、漏报代价决定，不能用最终测试集反复试阈值。

### 8.2 回归指标

- **MAE**：平均绝对误差，较容易解释，对极端误差相对不敏感。
- **MSE / RMSE**：更重罚大误差；RMSE 与目标量纲相同。
- **$R^2$**：相对于基准均值预测的拟合程度；可能为负，不等于百分比准确率。
- **MAPE**：目标接近 0 时不稳定，不适用于所有场景。

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

pred = model.predict(X_test)
print("MAE:", mean_absolute_error(y_test, pred))
print("RMSE:", mean_squared_error(y_test, pred) ** 0.5)
print("R²:", r2_score(y_test, pred))
```

### 8.3 交叉验证

```python
from sklearn.model_selection import StratifiedKFold, cross_validate

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = cross_validate(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring=["accuracy", "f1", "roc_auc"],
    return_train_score=True,
)
print(results["test_f1"].mean(), results["test_f1"].std())
```

交叉验证用于模型选择和估计稳定性。最终测试集仍需保留，不能因做了交叉验证就把测试集也用于挑模型。

---

## 9. 超参数搜索

### 9.1 GridSearchCV

适合参数范围较小、候选值有限的情况：

```python
from sklearn.model_selection import GridSearchCV, StratifiedKFold

param_grid = {
    "classifier__C": [0.01, 0.1, 1, 10],
    "classifier__class_weight": [None, "balanced"],
}

search = GridSearchCV(
    model,
    param_grid=param_grid,
    scoring="f1",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    n_jobs=-1,
    refit=True,
)
search.fit(X_train, y_train)
print(search.best_params_)
best_model = search.best_estimator_
```

### 9.2 RandomizedSearchCV

参数空间大时，可随机采样一部分组合，往往比穷举更有效。还有其他搜索策略，但应先保证数据拆分、指标和搜索空间设置正确。

注意：

- 参数名应带流水线步骤前缀，例如 `classifier__max_depth`。
- 不要用测试集挑超参数。
- 参数搜索越多，越容易对验证结果过拟合；严格场景可采用嵌套交叉验证。
- `n_jobs=-1` 会使用多个 CPU 核心；在资源受限环境中适当限制并行度。

---

## 10. 类别不平衡

类别不平衡时，不要只报告准确率。应结合混淆矩阵、精确率、召回率、F1、PR-AUC 和业务成本评估。

可尝试：

- `class_weight="balanced"`（仅适用于支持该参数的估计器）。
- 在验证集上调整分类阈值。
- 对训练集进行重采样；重采样只能在每个训练折内部执行。
- 收集更多少数类样本或重新审视标签定义。

不要在拆分前对全体数据过采样或欠采样，否则验证集会被污染。需要重采样流水线时，通常使用 `imbalanced-learn` 的 `Pipeline`，并确保采样器只作用于训练阶段。

---

## 11. 特征选择、解释与诊断

### 11.1 特征选择

可根据问题使用 `SelectKBest`、递归特征消除、正则化模型或基于树的筛选。特征选择必须放入流水线并在每个训练折内拟合，不能先用全量标签筛特征再做交叉验证。

### 11.2 特征重要性

- 线性模型系数受特征缩放、共线性和编码方式影响。
- 树模型的 impurity-based importance 可能偏好取值种类较多的特征。
- **Permutation importance** 可以在独立验证数据上测量打乱某特征造成的性能下降，但相关特征会使解释变复杂。
- `sklearn.inspection` 中的部分工具可用于特征置换、部分依赖等分析。

重要性反映模型如何利用数据，不代表因果关系。解释结果应结合领域知识，并检查不同数据切片上的错误。

### 11.3 诊断模型

至少检查：

- 训练分数与验证分数差距（过拟合或欠拟合）。
- 混淆矩阵、残差分布和高误差样本。
- 不同地区、时间、设备、用户群体等子群体表现。
- 预测概率是否校准（如业务依赖概率决策）。
- 数据漂移、缺失率变化和特征定义变化。

---

## 12. 保存和加载模型

```python
import joblib

joblib.dump(best_model, "model.joblib")
loaded_model = joblib.load("model.joblib")
predictions = loaded_model.predict(new_data)
```

保存整个 `Pipeline`，不要只保存最后的分类器，否则预测时可能遗漏预处理步骤。

安全与兼容性注意：

- 不要加载来源不可信的 pickle/joblib 文件；反序列化可能执行任意代码。
- scikit-learn、NumPy、SciPy 等版本变化可能导致模型文件不兼容。记录训练环境、依赖版本、数据模式、特征列顺序和模型版本。
- 模型文件之外，还应维护训练代码、配置、评估结果和数据来源记录。
- 对长期部署的模型，应设计版本管理、回滚和重新训练流程。

---

## 13. 常见错误与排查

### `Expected 2D array, got 1D array`

`X` 需要二维形状。单条样本也应是形如 `(1, 特征数)` 的二维输入。对 DataFrame 选单列时，使用 `df[["column"]]`，而不是 `df["column"]`。

### 训练集准确率高，测试集很差

可能过拟合，也可能有训练和测试分布差异、泄漏或拆分方式不符合业务。检查样本重复、时间字段、实体分组、特征构造和验证流程。

### OneHotEncoder 遇到未知类别报错

使用 `handle_unknown="ignore"`，或保证训练与推理的数据契约一致。对未知值仍应监控，不要把类别变化悄悄忽略。

### 模型无法处理字符串或缺失值

先检查特征类型，使用数值填补、类别编码和列转换器；不要依赖随意转成数字的做法。

### 交叉验证很慢

缩小搜索空间、先用简单基线、减少折数做初筛、限制并行任务；避免同时在多层搜索中无限并行。

---

## 14. 最佳实践清单

1. **先定义问题与评估指标**：指标应对应实际决策成本，而不是默认使用 accuracy。
2. **先拆分数据，再做任何需要拟合的预处理**：插补、缩放、编码、特征选择都不能提前在全数据上拟合。
3. **把预处理和模型放进 Pipeline**：交叉验证、调参、上线推理使用同一条流程。
4. **按照真实部署场景拆分**：时间、用户、设备、医院等分组结构要体现在验证设计中。
5. **保留独立测试集**：测试集只用于最终评估，不反复据此改模型。
6. **建立简单基线**：例如多数类分类器、线性模型或简单树模型，再判断复杂模型是否真正有收益。
7. **报告均值与波动**：交叉验证应关注不同折的稳定性，不只看单次分数。
8. **控制随机性并记录环境**：固定随机种子；记录 Python、scikit-learn 和依赖版本。随机种子不保证不同软件版本、硬件或并行设置下完全一致。
9. **检查数据泄漏与重复样本**：特别注意目标信息、未来信息、ID、全局统计和预处理步骤。
10. **处理类别不平衡时只在训练折操作**：同时评估概率、阈值和实际错误成本。
11. **保存完整流水线与数据契约**：明确特征名称、顺序、类型、单位、缺失值和类别处理方式。
12. **不要过度解读重要性**：模型相关性解释不能直接证明因果。
13. **监控线上数据和性能**：观察输入分布、缺失率、预测分布及有标签后的实际指标。
14. **遵守隐私与治理要求**：最小化敏感数据使用，确保数据访问、保存和模型决策满足适用规范。

---

## 15. 一个可复用的二分类模板

```python
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# df 应为已读取并经过基本质量检查的数据
TARGET = "target"
X = df.drop(columns=TARGET)
y = df[TARGET]

numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(exclude="number").columns.tolist()

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_result = cross_validate(
    pipeline, X_train, y_train, cv=cv,
    scoring=["f1", "roc_auc"], n_jobs=-1,
)
print("CV F1:", cv_result["test_f1"].mean(), "+/-", cv_result["test_f1"].std())
print("CV ROC-AUC:", cv_result["test_roc_auc"].mean())

pipeline.fit(X_train, y_train)
pred = pipeline.predict(X_test)
print(classification_report(y_test, pred))

if hasattr(pipeline, "predict_proba") and y_test.nunique() == 2:
    positive_proba = pipeline.predict_proba(X_test)[:, 1]
    print("Test ROC-AUC:", roc_auc_score(y_test, positive_proba))
```

运行前确认目标列确实是二分类标签，类别数量足以进行分层拆分，并根据实际问题调整指标、特征列和模型。对于多分类问题，ROC-AUC 的配置与正类列选择需要相应调整。

---

## 16. 学习路线

1. 熟悉 NumPy、pandas 与基本数据检查。
2. 学会训练集/测试集拆分、指标和交叉验证。
3. 用 Logistic Regression、决策树和随机森林完成一个小项目。
4. 重点掌握 `Pipeline`、`ColumnTransformer` 和无泄漏调参。
5. 学习特征工程、类别不平衡、概率阈值和模型诊断。
6. 最后学习模型持久化、部署接口、数据漂移监控与再训练。

建议从一个定义清晰的小型真实数据集开始，先做可复现的基线，再逐步改进，而不是一开始就追求复杂模型或大量调参。
