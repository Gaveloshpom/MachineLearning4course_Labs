# Автор коду - Скицко Руслан Сергійович, гр. 642П, вар. 20
# Лабораторна робота 11 ІМОВІРНІСНИЙ ПІДХІД ДО ОБРОБКИ ПОСЛІДОВНИХ ДАНИХ
#**************************************************

import sys
import importlib.util
import importlib.machinery
import os

# Список критичних стандартних модулів
CRITICAL_MODULES = ["operator", "enum", "re", "functools", "collections"]

def fix_conflicts():
    """
    Перевіряє, чи немає конфлікту назв файлів користувача зі стандартними
    модулями Python. Якщо модуль завантажується з поточної директорії, примусово
    підвантажує стандартний.
    """
    stdlib_path = os.path.join(os.path.dirname(sys.executable), "Lib")
    for mod in CRITICAL_MODULES:
        spec = importlib.util.find_spec(mod)
        if spec and spec.origin:
            if os.getcwd() in spec.origin:
                print(f" Конфлікт: модуль '{mod}' завантажується з {spec.origin}")
                print(f" Автоматично підвантажую стандартний модуль з {stdlib_path}")
                loader = importlib.machinery.SourceFileLoader(
                    mod, os.path.join(stdlib_path, f"{mod}.py"))
                module = loader.load_module()
                sys.modules[mod] = module

# Виконати перевірку та виправлення перед імпортами
fix_conflicts()

import argparse
import sklearn_crfsuite
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Побудова аргументів командного рядка
def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Trains a Conditional Random Field classifier")
    parser.add_argument("--C1", dest="c1", required=False, type=float,
                        default=0.1, help="L1 регуляризація")
    parser.add_argument("--C2", dest="c2", required=False, type=float,
                        default=0.1, help="L2 регуляризація")
    parser.add_argument("--file", dest="filename", required=False, type=str,  \
        help="Файл із текстовим корпусом (по одному реченню в рядку)")
    return parser

# Функція для побудови ознак слова
"""
    Генерує набір ознак для слова у реченні.
    word  - саме слово
    i     - позиція слова у реченні
    sent  - повне речення (список слів)
"""
def word_features(word, i, sent):
    return {
        "word": word,
        "is_first": i == 0,                 # чи перше слово у реченні
        "is_last": i == len(sent)-1,        # чи останнє слово
        # чи починається з великої літери
        "is_capitalized": word[0].upper() == word[0],
        "is_numeric": word.isdigit(),       # чи є число
        "prev_word": "" if i == 0 else sent[i-1],   # попереднє слово
        "next_word": "" if i == len(sent)-1 else sent[i+1], # наступне слово
    }

# Клас CRF-моделі
class CRFModel(object):
    def __init__(self, c1=0.1, c2=0.1):
        # Ініціалізація CRF з параметрами регуляризації
        self.clf = sklearn_crfsuite.CRF(
            algorithm="lbfgs",
            c1=c1, c2=c2,
            max_iterations=100,
            all_possible_transitions=True,
        )

    """
    Завантажує корпус текстів:
    - Якщо задано файл, читає його (кожен рядок = речення).
    - Якщо файл не заданий, використовує приклад.
    Повертає train/test дані.
    """
    def load_data(self, filename=None):
        if filename:
            with open(filename, "r", encoding="utf-8") as f:
                sentences = [line.strip() for line in f if line.strip()]
        else:
            # Невеликий приклад, якщо не задано файл
            sentences = [
                "hello world",
                "python crfsuite is cool",
                "conditional random fields",
                "sequence labeling with crf",
                "machine learning for text"
            ]

        # Побудова ознак і міток для кожного речення
        X, y = [], []
        for s in sentences:
            tokens = s.split()
            X.append([word_features(w, i, tokens) for i, w in enumerate(tokens)])
            y.append(tokens)  # як мітки беремо самі слова (можна замінити на теги)

        # Поділ на train/test
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3,
                                                            random_state=42)
        return X_train, X_test, y_train, y_test
    """Навчання моделі CRF"""
    def train(self, X_train, y_train):        
        self.clf.fit(X_train, y_train)

    """
    Оцінка точності на тестових даних.
    Повертає token-level accuracy та передбачені послідовності.
    """
    def evaluate(self, X_test, y_test):
        y_pred = self.clf.predict(X_test)

        correct, total = 0, 0
        for yt, yp in zip(y_test, y_pred):
            for t1, t2 in zip(yt, yp):
                if t1 == t2:
                    correct += 1
                total += 1
        accuracy = correct / total if total > 0 else 0.0

        return accuracy, y_pred

    """
    Передбачення для однієї послідовності ознак.
    """
    def classify(self, input_seq):
        return self.clf.predict([input_seq])[0]

# Допоміжна функція для виводу результатів
def convert_to_sentence(tokens):
    return " ".join(tokens)

if __name__ == "__main__":
    print('Робота 11.6 "Ідентифікація літерних послідовностей за допомогою CRF"')
    print('Виконав: ст. гр. 642П Скицко Руслан Сергійович, вар. 20')
    print('*********************************************')
    args = build_arg_parser().parse_args()
    c1, c2, filename = args.c1, args.c2, args.filename

    # Створення моделі
    crf = CRFModel(c1, c2)

    # Завантаження даних (із файлу або прикладу)
    X_train, X_test, y_train, y_test = crf.load_data(filename)

    # Навчання
    print("\nTraining the CRF model...")
    crf.train(X_train, y_train)

    # Оцінка якості
    score, y_pred = crf.evaluate(X_test, y_test)
    print("\nToken-level Accuracy =", str(round(score * 100, 2)) + "%")

    # Побудова графіку точності для кожного тестового речення
    sentence_acc = []
    for yt, yp in zip(y_test, y_pred):
        correct = sum(t1 == t2 for t1, t2 in zip(yt, yp))
        acc = correct / len(yt)
        sentence_acc.append(acc)

    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(sentence_acc) + 1), sentence_acc, marker="o")
    plt.title("Accuracy per test sentence")
    plt.xlabel("Sentence index")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.grid(True)
    # Підпис вікон графіків
    for num in plt.get_fignums():
        plt.figure(num).canvas.manager.set_window_title('Скицко Руслан Сергійович, 642П, 20 варіант')
    plt.show()

    # Приклади класифікації
    for i in range(len(X_test)):
        print("\nOriginal  =", convert_to_sentence(y_test[i]))
        predicted = crf.classify(X_test[i])
        print("Predicted =", convert_to_sentence(predicted))
