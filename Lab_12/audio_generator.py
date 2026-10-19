# Автор коду - Скицко Руслан Сергійович, гр. 642П, вар. 20
# Лабораторна робота 12 СТВОРЕННЯ СИСТЕМ РОЗПІЗНАВАННЯ МОВЛЕННЯ
#**************************************************

print('Робота 12.3 "Генерування аудіосигналів"')
print('Виконав: ст. гр. 642П Скицко Руслан Сергійович, вар. 20')
print('*********************************************')

import numpy as np
import matplotlib.pyplot as plt
from scipy.io.wavfile import write

# Output file where the audio will be saved 
output_file = 'generated_audio.wav'

# Specify audio parameters
duration = 4  # in seconds
sampling_freq = 44100  # in Hz
tone_freq = 784 
min_val = -4 * np.pi
max_val = 4 * np.pi

# Generate the audio signal
t = np.linspace(min_val, max_val, duration * sampling_freq)
signal = np.sin(2 * np.pi * tone_freq * t)

# Add some noise to the signal
noise = 0.5 * np.random.rand(duration * sampling_freq)
signal += noise

# Scale it to 16-bit integer values
scaling_factor = np.power(2, 15) - 1
signal_normalized = signal / np.max(np.abs(signal))
signal_scaled = np.int16(signal_normalized * scaling_factor)

# Save the audio signal in the output file 
write(output_file, sampling_freq, signal_scaled)

# Extract the first 200 values from the audio signal 
signal = signal[:200]

# Construct the time axis in milliseconds
time_axis = 1000 * np.arange(0, len(signal), 1) / float(sampling_freq) 

# Plot the audio signal
plt.plot(time_axis, signal, color='blue')
plt.xlabel('Time (milliseconds)')
plt.ylabel('Amplitude')
plt.title('Generated audio signal')
# Підпис вікон графіків
for num in plt.get_fignums():
    plt.figure(num).canvas.manager.set_window_title('Скицко Руслан Сергійович, 642П, 20 варіант')
plt.show()
