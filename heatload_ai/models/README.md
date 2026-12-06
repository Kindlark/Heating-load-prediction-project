# Подключённая модель

`xgboost.json` — сохранённая XGBoost Regressor модель из ноутбука `untitled1.ipynb`.

- Целевая переменная: `Y1` (Heating Load).
- Признаки: `X1`–`X8` в этом порядке.
- В JSON: 8 признаков, 404 дерева, objective `reg:squarederror`.
- Загрузка: `XGBRegressor().load_model("models/xgboost.json")`.
- Приложение передаёт DataFrame с именованными колонками X1–X8 без дополнительного scaler/encoder, как в ноутбуке.

Файл модели — доверенный артефакт проекта. Для воспроизводимости рекомендуется использовать XGBoost 3.x.
