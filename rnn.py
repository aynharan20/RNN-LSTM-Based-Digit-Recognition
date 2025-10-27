import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

x_train = x_train / 255.0
x_test = x_test / 255.0

model = keras.Sequential([
    keras.layers.LSTM(128, return_sequences=True, input_shape=(28, 28)),
    keras.layers.LSTM(64),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

history = model.fit(x_train, y_train, epochs=3, batch_size=128, validation_split=0.1, verbose=2)

test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"\nTest Accuracy: {test_acc * 100:.2f}%")

plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('RNN (LSTM) Digit Recognition')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

index = np.random.randint(0, len(x_test))
img = x_test[index].reshape(1, 28, 28)
prediction = np.argmax(model.predict(img), axis=-1)
plt.imshow(x_test[index], cmap='gray')
plt.title(f"Predicted: {prediction[0]}, Actual: {y_test[index]}")
plt.axis('off')
plt.show()
