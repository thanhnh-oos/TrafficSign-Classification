import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Conv2D, MaxPool2D, Dense, Flatten, Dropout
import os

data = []
labels = []
classes = 43
cur_path = os.getcwd()

# read image and label
for i in range(classes):
    path = os.path.join(cur_path, 'train', str(i))
    images = os.listdir(path)

    for img_name in images:
        try:
            img_path = os.path.join(path, img_name)
            image = Image.open(img_path)
            image = image.resize((30, 30))
            image = np.array(image)

            if image.shape != (30, 30, 3):
                print("Bỏ qua ảnh không hợp lệ:", img_path)
                continue

            data.append(image)
            labels.append(i)
        except:
            print("Lỗi khi load ảnh:", img_path)

# transform numpy
data = np.array(data)
labels = np.array(labels)

print("Tổng ảnh:", data.shape)
print("Tổng nhãn:", labels.shape)

# Chia tập train/test
X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=43)

# One-hot encoding
y_train = to_categorical(y_train, classes)
y_test = to_categorical(y_test, classes)

# build model CNN
model = Sequential()
model.add(Conv2D(32, (5, 5), activation='relu', input_shape=X_train.shape[1:]))
model.add(Conv2D(32, (5, 5), activation='relu'))
model.add(MaxPool2D((2, 2)))
model.add(Dropout(0.25))
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPool2D((2, 2)))
model.add(Dropout(0.25))
model.add(Flatten())
model.add(Dense(256, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(classes, activation='softmax'))

# Biên dịch
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# train
epochs = 15
history = model.fit(X_train, y_train, batch_size=32, epochs=epochs,
                    validation_data=(X_test, y_test), verbose=1)

# save model
model.save("my_model.keras")

# draw a chart Accuracy và Loss
plt.figure(0)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()
