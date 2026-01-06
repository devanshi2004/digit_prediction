import tensorflow as tf
import numpy as np
import cv2
from tkinter import *
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

# -----------------------------
# 1. Load MNIST CNN model
# -----------------------------
def load_or_train_model():
    try:
        model = tf.keras.models.load_model("mnist_cnn.h5")
        print("Loaded saved model.")
        return model
    except Exception as e:
        messagebox.showinfo("Info", f"Model not found or error loading: {e}\nTraining new model. This may take a few minutes.")
        print("Training new model...")
        try:
            (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
            x_train = x_train.reshape(-1, 28, 28, 1) / 255.0
            x_test = x_test.reshape(-1, 28, 28, 1) / 255.0
            model = tf.keras.Sequential([
                tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
                tf.keras.layers.MaxPooling2D(),
                tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
                tf.keras.layers.MaxPooling2D(),
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(128, activation='relu'),
                tf.keras.layers.Dense(10, activation='softmax')
            ])
            model.compile(optimizer='adam',
                          loss='sparse_categorical_crossentropy',
                          metrics=['accuracy'])
            model.fit(x_train, y_train, epochs=3, batch_size=128, validation_split=0.1)
            model.save("mnist_cnn.h5")
            print("Model trained and saved.")
            messagebox.showinfo("Info", "Model trained and saved.")
            return model
        except Exception as train_e:
            messagebox.showerror("Error", f"Failed to train model: {train_e}")
            raise train_e

model = load_or_train_model()

# -----------------------------
# 2. Preprocess uploaded image
# -----------------------------
def preprocess_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Failed to load image. Please upload a valid image file.")
    # Invert colors
    img = 255 - img
    # Thresholding
    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Find contours to crop digit
    coords = cv2.findNonZero(img)
    if coords is None:
        raise ValueError("No digit detected in image.")
    x, y, w, h = cv2.boundingRect(coords)
    digit = img[y:y+h, x:x+w]
    # Resize longest side to 20
    if h > w:
        factor = 20 / h
    else:
        factor = 20 / w
    digit = cv2.resize(digit, None, fx=factor, fy=factor)
    # Create 28x28 canvas
    canvas = np.zeros((28,28), dtype=np.uint8)
    y_offset = (28 - digit.shape[0]) // 2
    x_offset = (28 - digit.shape[1]) // 2
    canvas[y_offset:y_offset+digit.shape[0], x_offset:x_offset+digit.shape[1]] = digit
    # Normalize
    canvas = canvas / 255.0
    # Shape for CNN
    canvas = canvas.reshape(1, 28, 28, 1)
    return canvas

# -----------------------------
# 3. Tkinter GUI
# -----------------------------
root = Tk()
root.title("MNIST Digit Recognizer")
root.geometry("400x500")
root.config(bg="white")

img_label = Label(root, bg="white")
img_label.pack(pady=20)

result_label = Label(root, text="Prediction: ", font=("Arial", 20), bg="white")
result_label.pack()

uploaded_image_path = None

def upload_image():
    global uploaded_image_path

    file_path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.png;*.jpg;*.jpeg")]
    )
    if not file_path:
        return

    uploaded_image_path = file_path

    img = Image.open(file_path)
    img = img.resize((200, 200))
    tk_img = ImageTk.PhotoImage(img)
    img_label.config(image=tk_img)
    img_label.image = tk_img

    result_label.config(text="Prediction: ")

def predict_digit():
    if uploaded_image_path is None:
        messagebox.showerror("Error", "Upload an image first!")
        return

    try:
        processed = preprocess_image(uploaded_image_path)
        pred = model.predict(processed)
        digit = np.argmax(pred)

        result_label.config(text=f"Prediction: {digit}")

    except Exception as e:
        messagebox.showerror("Error", str(e))


Button(root, text="Upload Image", command=upload_image, font=("Arial", 14)).pack(pady=10)
Button(root, text="Predict Digit", command=predict_digit, font=("Arial", 14)).pack(pady=10)

root.mainloop()
