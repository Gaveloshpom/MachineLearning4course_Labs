# Автор коду - Скицко Руслан Сергійович, гр. 642П, вар. 20
# Лабораторна робота 13 ВИЯВЛЕННЯ ТА ВІДСТЕЖЕННЯ ОБ'ЄКТІВ
#**************************************************

print("Робота 13.2 \"Обчислення різниці між кадрами\"")
print('Виконав: ст. гр. 642П Скицко Руслан Сергійович, вар. 20')
print('*********************************************')
# Підпис вікон OpenCV (латиницею: заголовки вікон highgui не підтримують кирилицю)
SIGN = ' | Skytsko Ruslan Serhiiovych, 642P, var. 20'

import cv2
import numpy as np
import os

"""
Обчислює різницю між трьома послідовними кадрами для виділення руху.
Використовуємо дві різниці:
    diff1 = next - current
    diff2 = current - previous
Після цього застосовуємо побітову операцію AND,
щоб виділити лише ті області, які змінились між обома сусідніми кадрами.
"""
def frame_diff(prev_frame, cur_frame, next_frame):
    # різниця між поточним і наступним кадром
    diff1 = cv2.absdiff(next_frame, cur_frame)
    # різниця між поточним і попереднім кадром
    diff2 = cv2.absdiff(cur_frame, prev_frame)
    # залишаємо тільки ті пікселі, де були зміни в обох випадках
    return cv2.bitwise_and(diff1, diff2)    

"""
Зчитує один кадр з вебкамери, зменшує його масштаб і конвертує у відтінки сірого.
Повертає:
    gray  – кадр у відтінках сірого для аналізу руху
    frame – кольоровий кадр для можливого збереження
"""
def get_frame(cap, scaling_factor):
    _, frame = cap.read()  # читаємо поточний кадр з відеопотоку
    frame = cv2.resize(frame, None, fx=scaling_factor, fy=scaling_factor,
        interpolation=cv2.INTER_AREA)  # зменшуємо розмір для швидшої обробки
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)  # переводимо у відтінки сірого
    return gray, frame

if __name__ == '__main__':
    # відкриваємо відеопотік з вебкамери (0 – перша камера у системі)
    cap = cv2.VideoCapture(0)  
    scaling_factor = 0.5    # масштабуємо зображення (0.5 = зменшити у 2 рази)

    # зчитуємо три початкові кадри, щоб почати роботу
    prev_frame, prev_color = get_frame(cap, scaling_factor)
    cur_frame, cur_color = get_frame(cap, scaling_factor)
    next_frame, next_color = get_frame(cap, scaling_factor)

    save_counter = 0  # лічильник збережених кадрів
    output_dir = "motion_frames"
    # створюємо папку для збереження, якщо її ще немає
    os.makedirs(output_dir, exist_ok=True)  

    while True:
        # 1️⃣ Обчислюємо різницю кадрів – отримуємо зображення з рухом
        diff = frame_diff(prev_frame, cur_frame, next_frame)

        # 2️⃣ Бінаризуємо зображення, щоб залишити лише суттєві зміни
        #    Поріг = 30 → пікселі з малою різницею ігноруємо
        _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

        # 3️⃣ Інвертуємо результат, щоб силует був білим на чорному фоні
        #    (так простіше побачити об'єкт на екрані)
        silhouette = cv2.bitwise_not(thresh)

        # 4️⃣ Підраховуємо кількість "білих" пікселів – показник інтенсивності руху
        motion_pixels = np.sum(thresh > 0)

        # 5️⃣ Відображаємо силует у вікні
        cv2.imshow('Object Movement (Silhouette)', silhouette)
        cv2.setWindowTitle('Object Movement (Silhouette)', 'Object Movement (Silhouette)' + SIGN)

        # 6️⃣ Якщо кількість пікселів із рухом перевищує поріг → зберігаємо кадри
        if motion_pixels > 500:
            save_counter += 1
            filename_sil = os.path.join(output_dir,
                                        f"silhouette_{save_counter}.png")
            filename_orig = os.path.join(output_dir, f"frame_{save_counter}.png")

            # зберігаємо як силует, так і кольоровий кадр
            cv2.imwrite(filename_sil, silhouette)
            cv2.imwrite(filename_orig, next_color)

            print(f"📸 Збережено кадри: {filename_sil} і {filename_orig}")

            # пауза 1.5 секунди, щоб користувач міг побачити силует перед зникненням
            cv2.waitKey(1500)

        # 7️⃣ Зсуваємо "вікно кадрів" – тепер cur стає prev,
        #      next стає cur і читаємо новий next
        prev_frame, prev_color = cur_frame, cur_color
        cur_frame, cur_color = next_frame, next_color
        next_frame, next_color = get_frame(cap, scaling_factor)

        # 8️⃣ Читаємо клавішу: якщо користувач натисне ESC (код 27) → вихід
        key = cv2.waitKey(10)
        if key == 27:
            print("🔚 Вихід із програми")
            break

    cap.release()           # закриваємо відеопотік
    cv2.destroyAllWindows() # закриваємо всі вікна OpenCV
