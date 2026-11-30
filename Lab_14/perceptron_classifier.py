# Автор коду - Скицко Руслан Сергійович, гр. 642П, вар. 20
# Лабораторна робота 14 ШТУЧНІ НЕЙРОННІ МЕРЕЖІ
#**************************************************

print('Робота 14.1 "Створення класифікатора на основі перцептрону"')
print('Виконав: ст. гр. 642П Скицко Руслан Сергійович, вар. 20')
print('*********************************************')

import numpy as np
import matplotlib.pyplot as plt
import neurolab as nl

# Load input data 
text = np.loadtxt('data_perceptron.txt')

# Separate datapoints and labels
data = text[:, :2]
labels = text[:, 2].reshape((text.shape[0], 1))

# Plot input data
plt.figure()
plt.scatter(data[:,0], data[:,1])
plt.xlabel('Dimension 1')
plt.ylabel('Dimension 2')
plt.title('Input data')

# Define minimum and maximum values for each dimension
dim1_min, dim1_max, dim2_min, dim2_max = 0, 1, 0, 1

# Number of neurons in the output layer
num_output = labels.shape[1]

# Define a perceptron with 2 input neurons (because we 
# have 2 dimensions in the input data)
dim1 = [dim1_min, dim1_max]
dim2 = [dim2_min, dim2_max]
perceptron = nl.net.newp([dim1, dim2], num_output)

# Train the perceptron using the data
error_progress = perceptron.train(data, labels, epochs=100, show=20, lr=0.03)

# Plot the training progress
plt.figure()
plt.plot(error_progress)
plt.xlabel('Number of epochs')
plt.ylabel('Training error')
plt.title('Training error progress')
plt.grid()

# Підпис вікон графіків
for num in plt.get_fignums():
    plt.figure(num).canvas.manager.set_window_title('Скицко Руслан Сергійович, 642П, 20 варіант')
plt.show()
