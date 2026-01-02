#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist, cifar10
from scipy.spatial.distance import cdist

# Load MNIST dataset
(x_train_mnist, y_train_mnist), (_, _) = mnist.load_data()

# Function to calculate L1 and L2 distances
def calculate_distances(image, dataset, distance_type):
    distances = cdist(image.flatten().reshape(1, -1), dataset.reshape(len(dataset), -1), distance_type)
    return distances

# Step 2: Take one random image from each class in MNIST and estimate L1 distance
np.random.seed(42)

# Store the results
l1_results_mnist = []

# Iterate over each class
for class_label in range(10):
    # Select one random image from the current class
    class_images = x_train_mnist[y_train_mnist == class_label]
    random_image = class_images[np.random.randint(0, len(class_images))]
    
    # Calculate L1 distances to every other class
    distances = calculate_distances(random_image, x_train_mnist, 'cityblock')
    
    # Save the results
    l1_results_mnist.append(distances)

# Display the results
for class_label, distances in enumerate(l1_results_mnist):
    print(f"Class {class_label}: L1 distances to other classes - {distances}")

# Step 3: Load CIFAR-10 dataset
(x_train_cifar, y_train_cifar), (_, _) = cifar10.load_data()

# Step 4: Take one random image from each class in CIFAR-10 and estimate L1 distance
# (Repeat similar steps as above with CIFAR-10)

# Store the results
l1_results_cifar = []

# Iterate over each class
for class_label in range(10):
    # Select one random image from the current class
    class_images = x_train_cifar[y_train_cifar.flatten() == class_label]
    random_image = class_images[np.random.randint(0, len(class_images))]
    
    # Calculate L1 distances to every other class
    distances = calculate_distances(random_image, x_train_cifar, 'cityblock')
    
    # Save the results
    l1_results_cifar.append(distances)

# Display the results
for class_label, distances in enumerate(l1_results_cifar):
    print(f"Class {class_label}: L1 distances to other classes - {distances}")

# Steps 5 and 6: Find the closest neighboring class (K=1) based on L1 distance
# (Repeat similar steps as above and calculate L2 distances)

# Function to find the closest neighboring class
def find_closest_class(distances):
    return np.argmin(distances)

# Store the results for L1 and L2 distances
closest_neigh_class_l1_mnist = []
closest_neigh_class_l2_mnist = []
closest_neigh_class_l1_cifar = []
closest_neigh_class_l2_cifar = []

# Iterate over each class for MNIST
for distances in l1_results_mnist:
    closest_class = find_closest_class(distances)
    closest_neigh_class_l1_mnist.append(closest_class)

# Iterate over each class for CIFAR-10
for distances in l1_results_cifar:
    closest_class = find_closest_class(distances)
    closest_neigh_class_l1_cifar.append(closest_class)

# Repeat steps with L2 distances

# Iterate over each class for MNIST
for class_label in range(10):
    # Select one random image from the current class
    class_images = x_train_mnist[y_train_mnist == class_label]
    random_image = class_images[np.random.randint(0, len(class_images))]
    
    # Calculate L2 distances to every other class
    distances = calculate_distances(random_image, x_train_mnist, 'euclidean')
    
    # Save the results
    closest_class = find_closest_class(distances)
    closest_neigh_class_l2_mnist.append(closest_class)

# Iterate over each class for CIFAR-10
for class_label in range(10):
    # Select one random image from the current class
    class_images = x_train_cifar[y_train_cifar.flatten() == class_label]
    random_image = class_images[np.random.randint(0, len(class_images))]
    
    # Calculate L2 distances to every other class
    distances = calculate_distances(random_image, x_train_cifar, 'euclidean')
    
    # Save the results
    closest_class = find_closest_class(distances)
    closest_neigh_class_l2_cifar.append(closest_class)

# Display the results for closest neighboring class based on L1 distance
print("\nClosest neighboring class for MNIST images (L1 distance):", closest_neigh_class_l1_mnist)
print("Closest neighboring class for CIFAR-10 images (L1 distance):", closest_neigh_class_l1_cifar)

# Display the results for closest neighboring class based on L2 distance
print("\nClosest neighboring class for MNIST images (L2 distance):", closest_neigh_class_l2_mnist)
print("Closest neighboring class for CIFAR-10 images (L2 distance):", closest_neigh_class_l2_cifar)


# In[4]:


import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import time

# Load MNIST dataset
(x_train_mnist, y_train_mnist), (x_test_mnist, y_test_mnist) = mnist.load_data()

# Flatten images for KNN classifier
x_train_mnist_flat = x_train_mnist.reshape(len(x_train_mnist), -1)
x_test_mnist_flat = x_test_mnist.reshape(len(x_test_mnist), -1)

# Step 1: Divide the MNIST data into train (80%) and test (20%)
x_train_split, _, y_train_split, _ = train_test_split(
    x_train_mnist_flat, y_train_mnist, test_size=0.2, random_state=42
)

# Function to train and test KNN classifier and estimate time
def knn_classifier(train_data, train_labels, test_data, test_labels, k, distance_type):
    knn = KNeighborsClassifier(n_neighbors=k, metric=distance_type)
    
    # Train the KNN classifier
    start_time = time.time()
    knn.fit(train_data, train_labels)
    training_time = time.time() - start_time
    
    # Test the KNN classifier
    start_time = time.time()
    accuracy = knn.score(test_data, test_labels)
    testing_time = time.time() - start_time
    
    return accuracy, training_time, testing_time

# Step 2, 3, 4: Run K-nearest neighbor classifier for K=5, 25, 55, and 105 on the test set using L1 distance
k_values = [5, 25, 55, 105]
distance_type_l1 = 'manhattan'  # L1 distance

for k in k_values:
    accuracy, training_time, testing_time = knn_classifier(
        x_train_split, y_train_split, x_test_mnist_flat, y_test_mnist, k, distance_type_l1
    )
    
    print(f"\nKNN Classifier with K={k} and L1 distance:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Training Time: {training_time:.4f} seconds")
    print(f"Testing Time: {testing_time:.4f} seconds")

# Step 5: Repeat steps 2, 3, and 4 with L2 as a distance function
distance_type_l2 = 'euclidean'  # L2 distance

for k in k_values:
    accuracy, training_time, testing_time = knn_classifier(
        x_train_split, y_train_split, x_test_mnist_flat, y_test_mnist, k, distance_type_l2
    )
    
    print(f"\nKNN Classifier with K={k} and L2 distance:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Training Time: {training_time:.4f} seconds")
    print(f"Testing Time: {testing_time:.4f} seconds")


# In[5]:


import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.datasets import mnist
from sklearn.model_selection import train_test_split

# Load MNIST dataset
(x_train_mnist, y_train_mnist), (x_test_mnist, y_test_mnist) = mnist.load_data()

# Normalize pixel values to be between 0 and 1
x_train_mnist = x_train_mnist / 255.0
x_test_mnist = x_test_mnist / 255.0

# Flatten images
x_train_mnist_flat = x_train_mnist.reshape(len(x_train_mnist), -1)
x_test_mnist_flat = x_test_mnist.reshape(len(x_test_mnist), -1)

# Step 1: Build a neural network with one hidden layer
def build_model(neurons_in_second_layer):
    model = Sequential([
        Dense(neurons_in_second_layer, activation='relu', input_shape=(784,)),
        Dense(10, activation='softmax')  # Assuming 10 classes for MNIST
    ])
    
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    return model

# Split the data into train and validation sets
x_train_split, x_val_split, y_train_split, y_val_split = train_test_split(
    x_train_mnist_flat, y_train_mnist, test_size=0.2, random_state=42
)

# Train and evaluate the model for different configurations
neurons_configurations = [784, 784, 2 * 784]  # Change as per steps 2 and 3
accuracies = []

for neurons_in_second_layer in neurons_configurations:
    model = build_model(neurons_in_second_layer)
    
    # Train the model
    model.fit(x_train_split, y_train_split, epochs=5, validation_data=(x_val_split, y_val_split), verbose=1)
    
    # Evaluate the model on the test set
    _, accuracy = model.evaluate(x_test_mnist_flat, y_test_mnist, verbose=0)
    accuracies.append(accuracy)

# Display accuracies for different configurations
for i, neurons_in_second_layer in enumerate(neurons_configurations):
    print(f"Accuracy for configuration {i+1}: {accuracies[i]:.4f}")


# In[6]:


import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten

# Load Fashion MNIST dataset
(x_train_fashion, y_train_fashion), (x_test_fashion, y_test_fashion) = fashion_mnist.load_data()

# Flatten images for KNN classifier
x_train_fashion_flat = x_train_fashion.reshape(len(x_train_fashion), -1)
x_test_fashion_flat = x_test_fashion.reshape(len(x_test_fashion), -1)

# Split the data into train and validation sets
x_train_split, x_val_split, y_train_split, y_val_split = train_test_split(
    x_train_fashion_flat, y_train_fashion, test_size=0.2, random_state=42
)

# Function to train and test KNN classifier
def knn_classifier(train_data, train_labels, test_data, test_labels, k):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(train_data, train_labels)
    accuracy = knn.score(test_data, test_labels)
    return accuracy

# Step 1: Apply KNN to Fashion MNIST
k_values = [5, 25, 55, 105]

for k in k_values:
    accuracy_knn = knn_classifier(x_train_split, y_train_split, x_val_split, y_val_split, k)
    print(f"KNN Classifier with K={k} on Fashion MNIST - Validation Accuracy: {accuracy_knn:.4f}")

# Step 2: Build MLP model for Fashion MNIST
model_mlp_fashion = Sequential([
    Flatten(input_shape=(28, 28)),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')  # Assuming 10 classes for Fashion MNIST
])

model_mlp_fashion.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Train the MLP model
model_mlp_fashion.fit(x_train_fashion, y_train_fashion, epochs=5, validation_split=0.2)

# Evaluate the MLP model on the test set
_, accuracy_mlp_fashion = model_mlp_fashion.evaluate(x_test_fashion, y_test_fashion, verbose=0)
print(f"\nMLP Classifier on Fashion MNIST - Test Accuracy: {accuracy_mlp_fashion:.4f}")


# In[ ]:




