import cv2
import numpy as np
import os
import sys
import tensorflow as tf

from sklearn.model_selection import train_test_split

EPOCHS = 10
IMG_WIDTH = 30
IMG_HEIGHT = 30
NUM_CATEGORIES = 43
TEST_SIZE = 0.4


def main():

    # Check command-line arguments
    if len(sys.argv) not in [2, 3]:
        sys.exit("Usage: python traffic.py data_directory [model.h5]")

    # Get image arrays and labels for all image files
    images, labels = load_data(sys.argv[1])

    # Split data into training and testing sets
    labels = tf.keras.utils.to_categorical(labels)
    x_train, x_test, y_train, y_test = train_test_split(
        np.array(images), np.array(labels), test_size=TEST_SIZE
    )

    # Get a compiled neural network
    model = get_model()

    # Fit model on training data
    model.fit(x_train, y_train, epochs=EPOCHS)

    # Evaluate neural network performance
    model.evaluate(x_test,  y_test, verbose=2)

    # Save model to file
    if len(sys.argv) == 3:
        filename = sys.argv[2]
        model.save(filename)
        print(f"Model saved to {filename}.")


def load_data(data_dir):
    images = []
    labels = []

    # Loop over each category directory
    for category in range(NUM_CATEGORIES):
        category_path = os.path.join(data_dir, str(category))

        # Skip if directory doesn't exist (safety)
        if not os.path.isdir(category_path):
            continue

        for filename in os.listdir(category_path):
            img_path = os.path.join(category_path, filename)

            # Read image
            image = cv2.imread(img_path)
            if image is None:
                continue  # Skip unreadable files

            # Resize to required dimensions
            image = cv2.resize(image, (IMG_WIDTH, IMG_HEIGHT))

            images.append(image)
            labels.append(category)

    return images, labels
    """
    Load image data from directory `data_dir`.

    Assume `data_dir` has one directory named after each category, numbered
    0 through NUM_CATEGORIES - 1. Inside each category directory will be some
    number of image files.

    Return tuple `(images, labels)`. `images` should be a list of all
    of the images in the data directory, where each image is formatted as a
    numpy ndarray with dimensions IMG_WIDTH x IMG_HEIGHT x 3. `labels` should
    be a list of integer labels, representing the categories for each of the
    corresponding `images`.
    """
    raise NotImplementedError


def get_model():
    """
    Returns a compiled convolutional neural network model.

    The model architecture:
    - Convolutional layers extract visual features
    - Pooling layers reduce dimensionality
    - Dense layers perform classification
    - Output layer uses softmax for multi-class classification
    """

    # Create a sequential model (layer-by-layer stack)
    model = tf.keras.models.Sequential()

    # =========================
    # 1. Convolutional Layer
    # =========================
    # 32 filters
    # Each filter size: 3x3
    # ReLU activation introduces non-linearity
    # input_shape = (width, height, color channels)
    model.add(tf.keras.layers.Conv2D(
        32, (3, 3),
        activation="relu",
        input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)
    ))
    # =========================
    # 2. Max Pooling Layer
    # =========================
    # Reduces spatial size (downsampling)
    # Pool size of 2x2 halves width and height
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(2, 2)))

    # =========================
    # 3. Second Convolutional Layer
    # =========================
    # More filters to detect more complex features
    model.add(tf.keras.layers.Conv2D(
        64, (3, 3),
        activation="relu"
    ))
    # =========================
    # 4. Second Pooling Layer
    # =========================
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(2, 2)))

    # =========================
    # 5. Flatten Layer
    # =========================
    # Converts 2D feature maps into 1D vector
    # Required before Dense layers
    model.add(tf.keras.layers.Flatten())

    # =========================
    # 6. Fully Connected Layer
    # =========================
    # 128 neurons for learning complex patterns
    model.add(tf.keras.layers.Dense(128, activation="relu"))

    # =========================
    # 7. Dropout Layer
    # =========================
    # Randomly disables 50% of neurons during training
    # Prevents overfitting
    model.add(tf.keras.layers.Dropout(0.5))

    # =========================
    # 8. Output Layer
    # =========================
    # One neuron per category (43 traffic signs)
    # Softmax gives probability distribution
    model.add(tf.keras.layers.Dense(NUM_CATEGORIES, activation="softmax"))

    # =========================
    # Compile Model
    # =========================
    model.compile(
        optimizer="adam",                   # Adaptive optimizer
        loss="categorical_crossentropy",    # Multi-class classification loss
        metrics=["accuracy"]                # Track accuracy
    )

    return model


if __name__ == "__main__":
    main()
