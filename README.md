# Airflow Homework Project

## Описание проекта
Проект для предсказания категорий цен на автомобили с использованием Apache Airflow.

## Структура проекта
- `dags/hw_dag.py` - DAG с двумя задачами (pipeline и predict)
- `modules/pipeline.py` - обучение ML модели
- `modules/predict.py` - предсказания на тестовых данных
- `data/train/` - тренировочные данные
- `data/test/` - тестовые данные
- `docker-compose.yaml` - конфигурация Docker

## Установка и запуск
1. Клонировать репозиторий
2. Запустить: `docker-compose up -d`
3. Открыть Airflow UI: http://localhost:8081
4. Запустить DAG `car_price_prediction`

## Результаты
После выполнения DAG создается файл `data/predictions/predictions.csv` с предсказаниями.