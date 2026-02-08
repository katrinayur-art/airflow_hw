import logging
import os
from datetime import datetime
import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Укажем путь к файлам проекта:
path = os.environ.get('PROJECT_PATH', '.')


def pipeline() -> None:
    # Настройка логирования
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    logging.info("Starting ULTRA SIMPLE ML pipeline...")

    try:
        # Загружаем данные
        data_path = f'{path}/data/train/homework.csv'
        logging.info(f"Loading data from: {data_path}")

        df = pd.read_csv(data_path)
        logging.info(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

        # ОЧЕНЬ простая подготовка - только числовые колонки
        numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
        numeric_cols = [col for col in numeric_cols if col not in ['id', 'price', 'lat', 'long']]

        X = df[numeric_cols].fillna(0)
        y = df['price_category']

        logging.info(f"Using {len(numeric_cols)} numeric features")
        logging.info(f"Features shape: {X.shape}, Target shape: {y.shape}")
        logging.info(f"Target distribution:\n{y.value_counts()}")

        # Обучаем ОЧЕНЬ простую модель
        logging.info("Training simple RandomForest model...")
        model = RandomForestClassifier(n_estimators=10, random_state=42, max_depth=5)  # Маленькая модель
        model.fit(X, y)

        # Простая оценка
        score = model.score(X, y)
        logging.info(f"Model accuracy (on training): {score:.4f}")

        # Сохраняем модель
        models_dir = f'{path}/data/models'
        os.makedirs(models_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d%H%M")
        model_filename = f'{models_dir}/cars_pipe_{timestamp}.pkl'

        with open(model_filename, 'wb') as file:
            pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)

        logging.info(f'Model saved as {model_filename}')

        # Также сохраняем с фиксированным именем
        fixed_filename = f'{models_dir}/latest_model.pkl'
        with open(fixed_filename, 'wb') as file:
            pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)

        logging.info(f'Also saved as {fixed_filename} for testing')

        # Выводим информацию
        print("\n" + "=" * 60)
        print("МОДЕЛЬ УСПЕШНО ОБУЧЕНА И СОХРАНЕНА")
        print("=" * 60)
        print(f"Модель: Simple RandomForest (10 trees)")
        print(f"Точность: {score:.4f}")
        print(f"Файлы сохранены:")
        print(f"  {model_filename}")
        print(f"  {fixed_filename}")

        # Проверяем что модель можно загрузить
        try:
            with open(fixed_filename, 'rb') as f:
                loaded_model = pickle.load(f)
            print(f"✓ Модель успешно загружена обратно")

            # Тестовое предсказание
            test_sample = X.iloc[[0]]
            prediction = loaded_model.predict(test_sample)
            print(f"✓ Тестовое предсказание: {prediction[0]}")
        except Exception as e:
            print(f"✗ Ошибка при проверке модели: {e}")

        print("=" * 60)

    except Exception as e:
        logging.error(f"Error in pipeline: {e}", exc_info=True)
        print(f"\n✗ ОШИБКА: {e}")
        raise


if __name__ == '__main__':
    pipeline()