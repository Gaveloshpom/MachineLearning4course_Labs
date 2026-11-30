# Автор коду - Скицко Руслан Сергійович, гр. 642П, вар. 20
# Лабораторна робота 16 ГЛИБОКЕ НАВЧАННЯ ТА ЗГОРТКОВІ НЕЙРОННІ МЕРЕЖІ
#**************************************************

print('Робота 16.1 "Створення лінійного регресора на основі перцептрона"')
print('Виконав: ст. гр. 642П Скицко Руслан Сергійович, вар. 20')
print('*********************************************')

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf  # тепер імпортуємо чистий TF2

# --- 1. Генеруємо дані ---
num_points = 1200
m_true = 0.2   # справжній коефіцієнт
c_true = 0.5   # справжнє зміщення

# Генеруємо точки y = mx + c + шум
x_data = np.random.normal(0.0, 0.8, num_points).astype(np.float32)
noise = np.random.normal(0.0, 0.04, num_points).astype(np.float32)
y_data = m_true * x_data + c_true + noise

# Візуалізація початкових даних
plt.scatter(x_data, y_data, s=5, c='yellow', edgecolor='red')
plt.title('Input data')
plt.xlabel('Dimension 0'); plt.ylabel('Dimension 1')
# Підпис вікон графіків
for num in plt.get_fignums():
    plt.figure(num).canvas.manager.set_window_title('Скицко Руслан Сергійович, 642П, 20 варіант')
plt.show()

# --- 2. Створюємо треновані параметри ---
# Тепер це звичайні tf.Variable, які оновлюються оптимізатором
W = tf.Variable(tf.random.uniform([1], -1.0, 1.0))  # weights
b = tf.Variable(tf.zeros([1]))                      # biases

# --- 3. Визначаємо модель ---
def model(x):
    """Пряма лінія y = Wx + b."""
    return W * x + b

# --- 4. Визначаємо функцію втрат ---
def loss_fn(y_true, y_pred):
    """Середньоквадратична помилка (MSE)."""
    return tf.reduce_mean(tf.square(y_true - y_pred))

# --- 5. Вибір оптимізатора ---
optimizer = tf.optimizers.SGD(learning_rate=0.5)

# --- 6. Цикл тренування ---
num_iterations = 10
y_min, y_max = np.min(y_data), np.max(y_data)
margin = 0.1 * (y_max - y_min)
plt.ylim([y_min - margin, y_max + margin])  # фіксуємо вісь Y

for step in range(num_iterations):
    # Записуємо обчислення всередині GradientTape
    with tf.GradientTape() as tape:
        y_pred = model(x_data)
        loss_value = loss_fn(y_data, y_pred)

    # Обчислюємо градієнти по W і b
    gradients = tape.gradient(loss_value, [W, b])

    # Оновлюємо параметри за допомогою оптимізатора
    optimizer.apply_gradients(zip(gradients, [W, b]))

    # Виводимо прогрес
    print(f"\nITERATION {step+1}")
    print(f"W = {W.numpy()[0]:.4f}, b = {b.numpy()[0]:.4f},  \
          loss = {loss_value.numpy():.6f}")

    # Візуалізація поточного результату
    plt.scatter(x_data, y_data, s=5, c='yellow', edgecolor='red', label='Data')
    plt.plot(x_data, model(x_data), color='blue', label='Prediction')
    plt.xlabel('Dimension 0')
    plt.ylabel('Dimension 1')
    plt.title(f'Iteration {step+1} of {num_iterations}')
    plt.legend()
    # Підпис вікон графіків
    for num in plt.get_fignums():
        plt.figure(num).canvas.manager.set_window_title('Скицко Руслан Сергійович, 642П, 20 варіант')
    plt.show()
