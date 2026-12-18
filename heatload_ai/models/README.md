# Подключённая модель

`xgboost.json` — сохранённая XGBoost Regressor модель (нативный Booster) из ноутбука `notebooks/model_training.ipynb`.

- Целевая переменная: `Y1` (Heating Load, кВт·ч/м²).
- Признаки (строго в этом порядке): `X1`–`X8` (Relative Compactness, Surface Area, Wall Area, Roof Area, Overall Height, Orientation, Glazing Area, Glazing Area Distribution).
- Параметры артефакта (проверено по `xgboost.json`): 404 дерева (`num_trees=404`, `best_iteration=403`), objective `reg:squarederror`, `num_feature=8`. Атрибут модели: `best_score` (validation RMSE при обучении) = **0.377956**.
- Загрузка: `xgb.Booster()` + `load_model("models/xgboost.json")`; вход — `xgb.DMatrix` с `feature_names=X1..X8`. Не использовать sklearn-обёртку `XGBRegressor` (см. README приложения).

## Оценка качества (воспроизведено, seed=42)

Воспроизводимый пересчёт: `python -m pip install -r requirements-dev.txt`, затем `python notebooks/evaluate_metrics.py` → `results/metrics_random_split.csv`, `results/metrics_group_split.csv`, `results/evaluation_summary.json`.

Данные: UCI ENB2012 (768 строк, 12 геометрий по X1–X5, по 64 строки на геометрию). Протокол ноутбука: split 70/15/15, `random_state=42`, `RandomizedSearchCV` (n_iter=30, 5-fold KFold, scoring neg RMSE) + early stopping 50. Метрики воспроизведены повторным расчётом; сохранённый артефакт проверен на том же split.

### Random split 70/15/15 (может завышать качество — геометрии пересекаются)

| Модель | Выборка | R² | MAE | RMSE | MAPE, % |
|---|---|---:|---:|---:|---:|
| **XGBoost (сохранённый артефакт)** | Validation | 0.9986 | 0.2832 | 0.3780 | 1.1877 |
| **XGBoost (сохранённый артефакт)** | Test | **0.9985** | **0.2527** | **0.3837** | **1.1938** |
| XGBoost (retrained ref) | Test | 0.9983 | 0.2754 | 0.4043 | 1.3183 |
| LightGBM (альтернатива) | Validation | 0.9983 | 0.3144 | 0.4144 | 1.3846 |
| LightGBM (альтернатива) | Test | 0.9982 | 0.2931 | 0.4225 | 1.4656 |
| RandomForest (альтернатива) | Test | 0.9976 | 0.3185 | 0.4811 | 1.4146 |
| GradientBoosting (альтернатива) | Test | 0.9973 | 0.3723 | 0.5181 | 1.8174 |
| Ridge (линейный ориентир) | Test | 0.9170 | 2.1683 | 2.8509 | 10.9359 |

Обоснование выбора: при сопоставимом R² XGBoost даёт меньшие MAE/RMSE/MAPE на test. LightGBM — близкая альтернатива.

### Group-split по геометрии (честная проверка на новых геометриях)

Группа = комбинация X1–X5 (12 групп). Разбиение: 8 геометрий train / 2 val / 2 test (геометрии теста не встречались в train). Модели обучены заново на train-группах.

| Модель | Схема | R² | MAE | RMSE | MAPE, % |
|---|---|---:|---:|---:|---:|
| Ridge (linear) | Group test (новые геометрии) | 0.9633 | 1.2198 | 1.5986 | 7.1488 |
| RandomForest | Group test (новые геометрии) | 0.9283 | 2.1522 | 2.2346 | 11.6010 |
| GradientBoosting | Group test (новые геометрии) | 0.9235 | 2.1354 | 2.3072 | 10.7332 |
| LightGBM (tuned ref) | Group test (новые геометрии) | 0.0796 | 7.5328 | 8.0051 | 49.0395 |
| XGBoost (retrained ref) | Group test (новые геометрии) | 0.8948 | 2.6823 | 2.7065 | 15.7018 |
| XGBoost (сохранённый артефакт) | Random test (геометрии пересекаются) | 0.9985 | 0.2527 | 0.3837 | 1.1938 |

Сохранённый артефакт в group-split не оценивается: он обучался на случайном 70% split и видел строки всех 12 геометрий, поэтому его метрики на удержанных геометриях были бы утечкой.

**Вывод:** на новых геометриях ошибка бустингов/деревьев резко растёт (MAE x7–10) — random-split переоценивает обобщение. Модель надёжна в пределах 12 известных геометрий датасета; перенос на новые формы зданий требует отдельной валидации/расширения данных.

## Гиперпараметры

- Подбор: `RandomizedSearchCV`, n_iter=30, 5-fold CV, scoring=neg RMSE; test отделён до подбора.
- XGBoost пространство: `n_estimators` [300,600,900], `max_depth` [2,3,4,5], `learning_rate` [0.01,0.03,0.05,0.1], `subsample` [0.7,0.85,1.0], `colsample_bytree` [0.7,0.85,1.0]; early stopping 50.
- LightGBM: `n_estimators` [300,600,900], `num_leaves` [7,15,31], `learning_rate` [0.01,0.03,0.05,0.1], `subsample/colsample_bytree` [0.7,0.85,1.0]; early stopping 50.

Файл модели — доверенный артефакт проекта. Для воспроизводимости рекомендуется XGBoost 3.x.
