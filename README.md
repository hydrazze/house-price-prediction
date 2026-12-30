# House Price Prediction

[Русский](#русский) | [English](#english)

## Русский

ML-проект по соревнованию [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) на Kaggle.

Цель проекта — предсказать стоимость жилой недвижимости (`SalePrice`) на основе характеристик домов. В рамках проекта реализованы исследовательский анализ данных, Feature Engineering, подбор гиперпараметров, классические ML-модели, нейронная сеть и ансамбли моделей.

### Результаты

| Модель | CV RMSE (log) | CV Std | Kaggle Public Score |
|---|---:|---:|---:|
| Weighted Voting (CatBoost + LightGBM, 3:1) | **0.122262** | 0.016517 | 0.12391 |
| Stacking (CatBoost + LightGBM + Ridge) | 0.122417 | 0.017282 | **0.12366** |
| CatBoost | 0.122945 | 0.015562 | 0.12554 |
| DNN (PyTorch, HuberLoss) | 0.137343 | 0.036282 | — |

Лучший результат кросс-валидации показал Weighted Voting из CatBoost и LightGBM с весами `[3, 1]`. Лучший результат среди отправленных решений на публичном лидерборде Kaggle показал Stacking — `0.12366`.

Результаты CV и публичного лидерборда могут различаться, поскольку это разные выборки. Кроме того, многократный подбор конфигураций по CV и публичному лидерборду может приводить к переобучению на выбранные оценки.

Подробные результаты экспериментов: [experiments.md](experiments.md).

### Что реализовано

- Exploratory Data Analysis и анализ пропущенных значений.
- Предобработка числовых, категориальных и порядковых признаков.
- Заполнение пропусков, StandardScaler, One-Hot Encoding и Ordinal Encoding.
- Feature Engineering:
  - `TotalSF` — общая площадь помещений;
  - `TotalBathrooms` — общее количество ванных комнат;
  - `TotalPorchSF` — общая площадь веранд;
  - `HouseAge` — возраст дома;
  - `RemodAge` — время после последней реконструкции;
  - `GarageAge` — возраст гаража;
  - `HasGarage` — наличие гаража;
  - `HasPool` — наличие бассейна.
- Классические ML-модели: Linear Regression, Ridge, Lasso, ElasticNet, KNN, Decision Tree, Random Forest.
- Градиентный бустинг: CatBoost, LightGBM и XGBoost.
- Подбор гиперпараметров и сравнение моделей.
- MLP на PyTorch с BatchNorm, Dropout, настраиваемыми функциями активации, оптимизаторами, функциями потерь и Early Stopping.
- VotingRegressor, Weighted VotingRegressor и StackingRegressor.
- 5-Fold Cross-Validation с фиксированным seed.
- Обучение финальной модели на всей тренировочной выборке и генерация CSV для Kaggle.

### Структура проекта

```text
house-price-prediction/
├── data/                       # train.csv, test.csv (локально)
├── outputs/                    # Kaggle submissions
├── src/
│   ├── config.py               # конфигурация проекта
│   ├── data.py                 # загрузка и подготовка данных
│   ├── features.py             # Feature Engineering
│   ├── models.py               # классические ML-модели
│   ├── preprocessing.py        # предобработка признаков
│   ├── validation.py           # Cross-Validation
│   ├── ensemble.py             # Voting и Stacking
│   └── plots.py                # визуализация
├── training/
│   ├── dataset.py              # PyTorch Dataset и DataLoader
│   ├── dl.py                   # оптимизаторы, функции потерь
│   ├── dnn.py                  # архитектура MLP
│   ├── early_stopping.py       # Early Stopping
│   ├── training.py             # цикл обучения
│   └── validation_dnn.py       # CV для DNN
├── experiments.md              # журнал экспериментов
├── requirements.txt
├── .gitignore
└── main.py                     # точка входа
```

### Установка и запуск

Создание виртуального окружения:

```bash
python -m venv .venv
```

Активация в Windows:

```bash
.venv\Scripts\activate
```

Установка зависимостей:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Скачайте `train.csv` и `test.csv` со [страницы данных Kaggle](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) и поместите их в директорию `data/`.

### Запуск экспериментов

Основные настройки находятся в `src/config.py`.

Для выбора типа эксперимента используется параметр `experiment_type`:

- `model` — обучение и оценка отдельной классической модели;
- `ensemble` — обучение и оценка ансамбля;
- `dnn` — обучение и оценка нейронной сети.

Для воспроизведения лучшего CV-результата:

```python
'experiment_type': 'ensemble',

'ensemble': {
    'method': 'VotingRegressor',
    'models': [
        'CatBoostRegressor',
        'LGBMRegressor'
    ],
    'weights': [3, 1],
    'cv': 5,
    'final_estimator_alpha': 1.0
},
```

Для генерации Kaggle submission:

```python
'submission': {
    'enabled': True,
    'filename': 'submission.csv'
},
```

Запуск:

```bash
python main.py
```

Программа выполняет 5-Fold Cross-Validation, затем обучает выбранную модель или ансамбль на всей тренировочной выборке и сохраняет предсказания в `outputs/`.

Целевая переменная предварительно преобразуется с помощью `np.log1p()`. Перед сохранением предсказаний выполняется обратное преобразование `np.expm1()`.

**Важно:** файлы с данными и сгенерированные submission-файлы не включены в Git.

**Стек:** Python, NumPy, Pandas, scikit-learn, PyTorch, CatBoost, LightGBM, XGBoost, Matplotlib, OmegaConf.

---

## English

An ML project for the [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) Kaggle competition.

The goal is to predict residential property prices (`SalePrice`) based on various house features. The project covers exploratory data analysis, feature engineering, hyperparameter tuning, classical machine learning models, a neural network, and ensemble learning.

### Results

| Model | CV RMSE (log) | CV Std | Kaggle Public Score |
|---|---:|---:|---:|
| Weighted Voting (CatBoost + LightGBM, 3:1) | **0.122262** | 0.016517 | 0.12391 |
| Stacking (CatBoost + LightGBM + Ridge) | 0.122417 | 0.017282 | **0.12366** |
| CatBoost | 0.122945 | 0.015562 | 0.12554 |
| DNN (PyTorch, HuberLoss) | 0.137343 | 0.036282 | — |

Weighted Voting with CatBoost and LightGBM (weights `[3, 1]`) achieved the best cross-validation result. Stacking achieved the best public Kaggle leaderboard score among the submitted models: `0.12366`.

Cross-validation and public leaderboard scores may differ because they are evaluated on different datasets. Repeated model selection based on CV and public leaderboard results may also lead to overfitting to these evaluation sets.

See [experiments.md](experiments.md) for detailed experiment results.

### Implemented features

- Exploratory Data Analysis and missing value analysis.
- Preprocessing of numerical, categorical and ordinal features.
- Missing value imputation, StandardScaler, One-Hot Encoding and Ordinal Encoding.
- Feature Engineering:
  - `TotalSF` — total square footage;
  - `TotalBathrooms` — total number of bathrooms;
  - `TotalPorchSF` — total porch area;
  - `HouseAge` — house age;
  - `RemodAge` — years since the last remodeling;
  - `GarageAge` — garage age;
  - `HasGarage` — garage availability;
  - `HasPool` — pool availability.
- Classical ML models: Linear Regression, Ridge, Lasso, ElasticNet, KNN, Decision Tree and Random Forest.
- Gradient boosting models: CatBoost, LightGBM and XGBoost.
- Hyperparameter tuning and model comparison.
- PyTorch MLP with BatchNorm, Dropout, configurable activation functions, optimizers, loss functions and Early Stopping.
- VotingRegressor, Weighted VotingRegressor and StackingRegressor.
- 5-Fold Cross-Validation with a fixed random seed.
- Final model training on the complete training dataset and Kaggle submission generation.

### Project structure

```text
house-price-prediction/
├── data/                       # local train.csv and test.csv
├── outputs/                    # Kaggle submissions
├── src/
│   ├── config.py               # project configuration
│   ├── data.py                 # data loading and preparation
│   ├── features.py             # feature engineering
│   ├── models.py               # classical ML models
│   ├── preprocessing.py        # feature preprocessing
│   ├── validation.py           # cross-validation
│   ├── ensemble.py             # Voting and Stacking
│   └── plots.py                # visualization
├── training/
│   ├── dataset.py              # PyTorch Dataset and DataLoader
│   ├── dl.py                   # optimizers and loss functions
│   ├── dnn.py                  # MLP architecture
│   ├── early_stopping.py       # Early Stopping
│   ├── training.py             # training loop
│   └── validation_dnn.py       # DNN cross-validation
├── experiments.md              # experiment log
├── requirements.txt
├── .gitignore
└── main.py                     # entry point
```

### Installation and usage

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Download `train.csv` and `test.csv` from the [Kaggle competition data page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) and place them in the `data/` directory.

### Running experiments

Main configuration settings are stored in `src/config.py`.

The `experiment_type` parameter selects the experiment:

- `model` — train and evaluate an individual classical model;
- `ensemble` — train and evaluate an ensemble;
- `dnn` — train and evaluate a neural network.

To reproduce the best CV result:

```python
'experiment_type': 'ensemble',

'ensemble': {
    'method': 'VotingRegressor',
    'models': [
        'CatBoostRegressor',
        'LGBMRegressor'
    ],
    'weights': [3, 1],
    'cv': 5,
    'final_estimator_alpha': 1.0
},
```

To generate a Kaggle submission:

```python
'submission': {
    'enabled': True,
    'filename': 'submission.csv'
},
```

Run the project:

```bash
python main.py
```

The program performs 5-Fold Cross-Validation, then fits the selected model or ensemble on the complete training dataset and saves predictions to `outputs/`.

The target variable is transformed using `np.log1p()`. Predictions are converted back to the original price scale using `np.expm1()` before saving.

**Note:** Dataset files and generated submission files are excluded from Git.

**Tech stack:** Python, NumPy, Pandas, scikit-learn, PyTorch, CatBoost, LightGBM, XGBoost, Matplotlib and OmegaConf.