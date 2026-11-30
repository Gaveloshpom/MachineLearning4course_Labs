# Автор коду - Скицко Руслан Сергійович, гр. 642П, вар. 20
# Лабораторна робота 16 ГЛИБОКЕ НАВЧАННЯ ТА ЗГОРТКОВІ НЕЙРОННІ МЕРЕЖІ
#**************************************************

print('Робота 16.3 "Створення класифікатора зображень на основі згорткової нейронної мережі"')
print('Виконав: ст. гр. 642П Скицко Руслан Сергійович, вар. 20')
print('*********************************************')

import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras import layers, models

# -------------------------------------------------
# 1. Завантаження та підготовка даних MNIST
# -------------------------------------------------
# Завантажуємо набір рукописних цифр MNIST (60k train + 10k test)
(x_train, y_train), (x_test, y_test) = \
    tf.keras.datasets.mnist.load_data()

# Перетворюємо пікселі з [0, 255] у [0, 1] для кращого навчання нейромережі
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Додаємо вимір "каналів" (batch, 28, 28, 1) – потрібно для Conv2D
x_train = x_train[..., tf.newaxis]
x_test = x_test[..., tf.newaxis]

# One-hot encoding міток (0–9 → вектор з 10 елементів)
num_classes = 10
y_train = tf.keras.utils.to_categorical(y_train, num_classes)
y_test = tf.keras.utils.to_categorical(y_test, num_classes)

# -------------------------------------------------
# 2. Побудова моделі CNN (еквівалент TF1-коду)
# -------------------------------------------------
model = models.Sequential([
    # Перший згортковий шар + ReLU
    layers.Conv2D(32, (5, 5), activation='relu', padding='same',
                  input_shape=(28, 28, 1)),
    # MaxPooling для зменшення розміру зображення в 2 рази
    layers.MaxPooling2D((2, 2), padding='same'),
    # Другий згортковий шар + ReLU
    layers.Conv2D(64, (5, 5), activation='relu', padding='same'),
    # Другий MaxPooling
    layers.MaxPooling2D((2, 2), padding='same'),
    # Перетворюємо 3D-вихід у вектор
    layers.Flatten(),
    # Повнозв'язний шар з 1024 нейронами
    layers.Dense(1024, activation='relu'),
    # Dropout для регуляризації (вимикає 50% нейронів)
    layers.Dropout(0.5),
    # Вихідний шар (10 класів + softmax)
    layers.Dense(num_classes, activation='softmax')
])

# -------------------------------------------------
# 3. Компіляція моделі
# -------------------------------------------------
model.compile(
    # Adam зі швидкістю навчання 0.0001
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss='categorical_crossentropy',        # багатокласова крос-ентропія
    metrics=['accuracy']                    # будемо вимірювати accuracy
)

# -------------------------------------------------
# 4. Callback для збереження найкращої моделі
# -------------------------------------------------
checkpoint_path = "saved_cnn_model.keras"
checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
    filepath=checkpoint_path,
    save_best_only=True, # зберігаємо лише модель з найкращою val_accuracy
    monitor='val_accuracy',
    mode='max',
    verbose=1
)

# -------------------------------------------------
# 5. Навчання моделі
# -------------------------------------------------
history = model.fit(
    x_train, y_train,
    batch_size=75,              # розмір міні-пакету
    epochs=5,                   # кількість епох (можна збільшити до 10-20)
    validation_split=0.1,       # 10% тренувальних даних – для валідації
    callbacks=[checkpoint_cb]   # автоматичне збереження найкращої моделі
)

# -------------------------------------------------
# 6. Оцінка на тестовому наборі
# -------------------------------------------------
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"\nTest accuracy: {test_acc:.4f}")

# -------------------------------------------------
# 7. Побудова графіків навчання
# -------------------------------------------------
plt.figure(figsize=(12, 5))

# Loss
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training & Validation Loss')
plt.legend()
plt.grid()

# Accuracy
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training & Validation Accuracy')
plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig("training_curves.png", dpi=150)  # збереження графіків у PNG
# Підпис вікон графіків
for num in plt.get_fignums():
    plt.figure(num).canvas.manager.set_window_title('Скицко Руслан Сергійович, 642П, 20 варіант')
plt.show()

# -------------------------------------------------
# 8. Завантаження найкращої моделі
# -------------------------------------------------
print("\nЗавантаження найкращої збереженої моделі...")
loaded_model = tf.keras.models.load_model(checkpoint_path)
loaded_loss, loaded_acc = loaded_model.evaluate(x_test, y_test)
print(f"Точність завантаженої моделі: {loaded_acc:.4f}")

# -------------------------------------------------
# 9. Візуалізація передбачень на випадкових прикладах
# -------------------------------------------------
print("\nПриклади передбачень:")

# Вибираємо 10 випадкових прикладів
indices = np.random.choice(len(x_test), 10, replace=False)
sample_images = x_test[indices]
sample_labels = np.argmax(y_test[indices], axis=1)

# Робимо передбачення
predictions = loaded_model.predict(sample_images)
predicted_classes = np.argmax(predictions, axis=1)

# Малюємо результати
plt.figure(figsize=(15, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(sample_images[i].squeeze(), cmap='gray')
    color = 'green' if predicted_classes[i] == sample_labels[i] else 'red'
    plt.title(f"Pred: {predicted_classes[i]}", color=color)
    plt.axis('off')

plt.suptitle("Передбачення моделі на випадкових зразках", fontsize=16)
plt.tight_layout()
plt.savefig("sample_predictions.png", dpi=150) # збереження прикладів у PNG
# Підпис вікон графіків
for num in plt.get_fignums():
    plt.figure(num).canvas.manager.set_window_title('Скицко Руслан Сергійович, 642П, 20 варіант')
plt.show()

print("\nЗбережено графіки навчання: training_curves.png")
print("Збережено приклади передбачень: sample_predictions.png")
