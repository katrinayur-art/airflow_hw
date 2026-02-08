import datetime as dt
import os
import sys

# Добавляем путь к проекту в sys.path
project_path = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, project_path)

from airflow.models import DAG
from airflow.operators.python import PythonOperator

# Импортируем ваши функции
from modules.pipeline import pipeline
from modules.predict import predict

args = {
    'owner': 'airflow',
    'start_date': dt.datetime(2022, 6, 10),
    'retries': 1,
    'retry_delay': dt.timedelta(minutes=1),
    'depends_on_past': False,
}

with DAG(
        dag_id='car_price_prediction',
        schedule_interval="00 15 * * *",
        default_args=args,
        catchup=False,
        tags=['ml', 'prediction', 'homework'],
        description='DAG для предсказания цен на автомобили',
) as dag:
    pipeline_task = PythonOperator(
        task_id='pipeline',
        python_callable=pipeline,
        dag=dag,
    )

    predict_task = PythonOperator(
        task_id='predict',
        python_callable=predict,
        dag=dag,
    )

    pipeline_task >> predict_task

    # Документация DAG
    dag.doc_md = """
    ## Car Price Prediction DAG

    Этот DAG выполняет ML pipeline для предсказания категорий цен на автомобили.

    ### Задачи:
    1. **pipeline** - обучение модели на данных из `data/train/homework.csv`
    2. **predict** - предсказание на тестовых данных из `data/test/`

    ### Пути:
    - Проект монтируется в: `/opt/airflow`
    - Модели сохраняются: `/opt/airflow/data/models/`
    - Предсказания сохраняются: `/opt/airflow/data/predictions/`
    """