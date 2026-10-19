# Автор коду - Скицко Руслан Сергійович, гр. 642П, вар. 20
# Лабораторна робота 12 СТВОРЕННЯ СИСТЕМ РОЗПІЗНАВАННЯ МОВЛЕННЯ
#**************************************************

print('Робота 12.7 "Розпізнавання української мови"')
print('Виконав: ст. гр. 642П Скицко Руслан Сергійович, вар. 20')
print('*********************************************')

import speech_recognition as sr
import pyaudio
import math

def Method(x):
    """Обчислює значення функції y для заданого x."""
    Num = math.log(x + 1) + 1.5 * math.pow(x, 5) + math.pow(x + 0.6e3, 1.0 / 3)
    Den = 1.25 * math.pow(10.0, -2.1) - math.pow(math.sin(x), 2)
    y = Num / Den
    return y

# створюємо об'єкт мікрофона
mic = sr.Microphone(device_index=0)

# створюємо розпізнавач
r = sr.Recognizer()

with mic as source:
    print("🎙 Назвіть число X українською:")
    r.adjust_for_ambient_noise(source)  # адаптація до шуму
    audio = r.listen(source)

# розпізнавання мовлення (українська мова)
try:
    X_text = r.recognize_google(audio, language="uk-UA")
    print("🔊 Ви сказали:", X_text)

    # пробуємо перетворити на число
    try:
        x = float(X_text.replace(",", "."))
        print(f"x = {x}")
        print(f"y = {Method(x)}")
    except ValueError:
        print("⚠️ Не вдалося перетворити розпізнаний текст у число!")

except sr.UnknownValueError:
    print("❌ Google не зміг розпізнати аудіо")
except sr.RequestError as e:
    print(f"⚠️ Помилка запиту до Google Speech API: {e}")
