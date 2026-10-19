# Автор коду - Скицко Руслан Сергійович
# Лабораторна робота 10 ОБРОБКА ПРИРОДНОЇ МОВИ
#**************************************************

print('Робота 10.4 "Перетворення слів у базові форми за допомогою лематизації"')
print('Виконав: Скицко Руслан Сергійович')
print('*********************************************')

from nltk.stem import WordNetLemmatizer
import nltk
nltk.download('wordnet')

input_words = ['writing', 'calves', 'be', 'branded', 'horse', 'randomize', 
        'possibly', 'provision', 'hospital', 'kept', 'scratchy', 'code']

# Create lemmatizer object 
lemmatizer = WordNetLemmatizer()

# Create a list of lemmatizer names for display
lemmatizer_names = ['NOUN LEMMATIZER', 'VERB LEMMATIZER']
formatted_text = '{:>24}' * (len(lemmatizer_names) + 1)
print('\n', formatted_text.format('INPUT WORD', *lemmatizer_names), 
        '\n', '='*75)

# Lemmatize each word and display the output
for word in input_words:
    output = [word, lemmatizer.lemmatize(word, pos='n'),
           lemmatizer.lemmatize(word, pos='v')]
    print(formatted_text.format(*output))
