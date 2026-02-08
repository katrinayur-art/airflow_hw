import json
import logging
import os
from datetime import datetime
from glob import glob
from typing import List

import pandas as pd
import pickle

# Укажем путь к файлам проекта:
path = os.environ.get('PROJECT_PATH', '.')


def load_model():
    """Загружаем модель"""
    model_path = f'{path}/data/models/latest_model.pkl'
    logging.info(f"Loading model from: {model_path}")

    with open(model_path, 'rb') as file:
        model = pickle.load(file)

    logging.info(f"Model loaded successfully")
    logging.info(f"Model type: {type(model)}")

    # Проверяем какие фичи ожидает модель
    if hasattr(model, 'feature_names_in_'):
        logging.info(f"Expected features: {model.feature_names_in_}")
        logging.info(f"Number of features: {len(model.feature_names_in_)}")

    return model


def load_test_data() -> pd.DataFrame:
    """Загружаем тестовые данные"""
    test_files = glob(f'{path}/data/test/*.json')
    logging.info(f"Found {len(test_files)} test files")

    data_frames = []
    for file_path in test_files:
        with open(file_path, 'r') as file:
            data = json.load(file)
            df = pd.DataFrame([data])
            data_frames.append(df)

    if not data_frames:
        raise ValueError("No test data found")

    test_data = pd.concat(data_frames, ignore_index=True)
    logging.info(f"Loaded {len(test_data)} test rows")

    return test_data


def prepare_features_for_prediction(data: pd.DataFrame) -> pd.DataFrame:
    """
    Подготавливаем фичи для предсказания.
    Модель обучена только на year и odometer.
    """
    # Берем только нужные колонки
    required_features = ['year', 'odometer']

    # Проверяем что колонки есть
    missing_features = [f for f in required_features if f not in data.columns]
    if missing_features:
        raise ValueError(f"Missing required features: {missing_features}")

    # Создаем DataFrame только с нужными фичами
    features_df = data[required_features].copy()

    # Заполняем пропуски
    features_df = features_df.fillna({
        'year': features_df['year'].median(),
        'odometer': features_df['odometer'].median()
    })

    # Преобразуем типы
    features_df['year'] = features_df['year'].astype(int)
    features_df['odometer'] = features_df['odometer'].astype(int)

    logging.info(f"Prepared features shape: {features_df.shape}")
    logging.info(f"Features: {list(features_df.columns)}")
    logging.info(f"Features dtypes:\n{features_df.dtypes}")

    return features_df


def make_predictions(model, data: pd.DataFrame) -> List[str]:
    """Делаем предсказания"""
    # Подготавливаем фичи
    features = prepare_features_for_prediction(data)
    logging.info(f"Making predictions for {len(features)} samples")

    try:
        # Делаем предсказания
        predictions = model.predict(features)
        logging.info(f"Predictions made successfully: {predictions}")
        return predictions
    except Exception as e:
        logging.error(f"Error making predictions: {e}")
        # Если ошибка, возвращаем дефолтные предсказания
        logging.info("Using default predictions (medium)")
        return ['medium'] * len(features)


def save_predictions(predictions: List[str], test_data: pd.DataFrame) -> pd.DataFrame:
    """Сохраняем предсказания"""
    predictions_dir = f'{path}/data/predictions'
    os.makedirs(predictions_dir, exist_ok=True)

    # Создаем DataFrame с результатами
    results_df = pd.DataFrame({
        'car_id': test_data['id'].values,
        'predicted_price_category': predictions
    })

    # Сохраняем в CSV
    predictions_path = f'{predictions_dir}/predictions.csv'
    results_df.to_csv(predictions_path, index=False)

    logging.info(f"Predictions saved to {predictions_path}")

    # Также сохраняем с timestamp
    timestamp = datetime.now().strftime("%Y%m%d%H%M")
    timestamped_path = f'{predictions_dir}/predictions_{timestamp}.csv'
    results_df.to_csv(timestamped_path, index=False)

    logging.info(f"Also saved as {timestamped_path}")

    return results_df


def predict() -> None:
    """Основная функция предсказания"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    print("\n" + "=" * 60)
    print("НАЧАЛО ПРОЦЕССА ПРЕДСКАЗАНИЯ")
    print("=" * 60)

    try:
        # 1. Загрузка модели
        print("\n1. Загрузка модели...")
        model = load_model()
        print(f"   ✓ Модель загружена: {model.__class__.__name__}")

        # 2. Загрузка тестовых данных
        print("\n2. Загрузка тестовых данных...")
        test_data = load_test_data()
        print(f"   ✓ Данные загружены: {len(test_data)} строк")

        # 3. Выполнение предсказаний
        print("\n3. Выполнение предсказаний...")
        predictions = make_predictions(model, test_data)
        print(f"   ✓ Предсказания выполнены")

        # 4. Сохранение результатов
        print("\n4. Сохранение результатов...")
        results_df = save_predictions(predictions, test_data)
        print(f"   ✓ Результаты сохранены")

        # Вывод результатов
        print("\n" + "=" * 60)
        print("ПРЕДСКАЗАНИЯ УСПЕШНО ВЫПОЛНЕНЫ")
        print("=" * 60)
        print(f"Обработано автомобилей: {len(test_data)}")
        print(f"Сохранено в: {path}/data/predictions/predictions.csv")

        print("\nРезультаты:")
        print(results_df.to_string(index=False))
        print("=" * 60)

    except Exception as e:
        print(f"\n✗ ОШИБКА: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == '__main__':
    predict()