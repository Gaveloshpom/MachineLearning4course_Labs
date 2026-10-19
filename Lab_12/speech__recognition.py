# Автор коду - Скицко Руслан Сергійович, гр. 642П, вар. 20
# Лабораторна робота 12 СТВОРЕННЯ СИСТЕМ РОЗПІЗНАВАННЯ МОВЛЕННЯ
#**************************************************

print('Робота 12.6 "Розпізнавання слів, що вимовляються"')
print('Виконав: ст. гр. 642П Скицко Руслан Сергійович, вар. 20')
print('*********************************************')

import speech_recognition as sr
import pyaudio
import math

def Method(x):
    Num = math.log(x + 1) + 1.5 * math.pow(x, 5) + math.pow(x+0.6e3,1.0/3);
    Den = 1.25 * math.pow(10.0, -2.1) - math.pow(math.sin(x), 2);
    y = Num / Den;
    return y

# створити об'єкт мікрофона 
mic = sr.Microphone(device_index=0)

# отримати аудіо з мікрофона
r = sr.Recognizer()
with mic as source:
    print("Назвіть число Х:")
    audio = r.listen(source)

# розпізнавати мовлення за допомогою розпізнавача Google
try:
    X = r.recognize_google(audio, language = "en")
    print("Розпізнавач мовлення Google вважає, що ви сказали: " + X)

    x = float(X)
    print("x = ", x)
    print("y = ", Method(x))
except sr.UnknownValueError:
    print("Google не може розпізнати аудіо!")
