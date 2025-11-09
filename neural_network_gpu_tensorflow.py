"""
GPU-Accelerated Neural Network with TensorFlow
===============================================
This example demonstrates the same neural network but using TensorFlow,
which automatically uses GPU if available (falls back to CPU if not).

Key differences from NumPy version:
- Automatic GPU acceleration
- More efficient computation with optimized operations
- Easier to scale to larger networks
- Built-in optimizers and loss functions
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Check GPU availability
print("=" * 60)
print("GPU AVAILABILITY CHECK")
print("=" * 60)
print(f"TensorFlow version: {tf.__version__}")
print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")
print(f"Built with CUDA: {tf.test.is_built_with_cuda()}")

# Get list of GPUs
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"\nFound {len(gpus)} GPU(s):")
    for gpu in gpus:
        print(f"  - {gpu}")
    # Enable memory growth to avoid allocating all GPU memory at once
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
else:
    print("\nNo GPU found. Using CPU (which is fine for this small example).")
print("=" * 60 + "\n")

# Set random seed for reproducibility
tf.random.set_seed(42)
np.random.seed(42)


class GPUNeuralNetwork(tf.keras.Model):
    """
    A simple 2-layer neural network using TensorFlow
    
    Architecture (same as NumPy version):
    - Input layer: 2 neurons (hours studied, hours slept)
    - Hidden layer: 3 neurons with sigmoid activation
    - Output layer: 1 neuron with sigmoid activation (probability of passing)
    
    TensorFlow automatically handles:
    - GPU placement of operations
    - Automatic differentiation (backpropagation)
    - Optimized matrix operations
    """
    
    def __init__(self, input_size=2, hidden_size=3, output_size=1):
        super(GPUNeuralNetwork, self).__init__()
        
        # Define layers
        # Dense = fully connected layer
        # kernel_initializer: how to initialize weights
        # use_bias: whether to include bias terms
        self.hidden_layer = tf.keras.layers.Dense(
            hidden_size,
            activation='sigmoid',
            input_shape=(input_size,),
            kernel_initializer=tf.keras.initializers.RandomNormal(mean=0.0, stddev=0.5, seed=42),
            use_bias=True,
            name='hidden_layer'
        )
        
        self.output_layer = tf.keras.layers.Dense(
            output_size,
            activation='sigmoid',
            kernel_initializer=tf.keras.initializers.RandomNormal(mean=0.0, stddev=0.5, seed=42),
            use_bias=True,
            name='output_layer'
        )
        
        # Track losses for visualization
        self.loss_history = []
    
    def call(self, inputs):
        """
        Forward pass: automatically runs on GPU if available
        
        TensorFlow operations (matmul, sigmoid, etc.) are GPU-accelerated
        if a GPU is present.
        """
        # Pass through hidden layer
        hidden = self.hidden_layer(inputs)
        
        # Pass through output layer
        output = self.output_layer(hidden)
        
        return output
    
    def train_step_manual(self, X, y, optimizer, loss_fn):
        """
        Manual training step showing what happens under the hood
        
        This demonstrates:
        1. Forward pass (on GPU if available)
        2. Loss calculation (on GPU)
        3. Automatic gradient computation (on GPU)
        4. Weight updates (on GPU)
        """
        # GradientTape records operations for automatic differentiation
        with tf.GradientTape() as tape:
            # Forward pass
            predictions = self(X, training=True)
            
            # Calculate loss
            loss = loss_fn(y, predictions)
        
        # Automatic backpropagation: compute gradients
        # This is like our manual backward() in NumPy version
        # but TensorFlow computes it automatically!
        gradients = tape.gradient(loss, self.trainable_variables)
        
        # Update weights using optimizer
        optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        
        return loss


def generate_training_data():
    """
    Generate the same training data as NumPy version
    
    Returns TensorFlow tensors (can be on GPU)
    """
    # Training data: [hours_studied, hours_slept]
    X = np.array([
        [3, 5],   # Low study, low sleep -> Fail
        [2, 6],   # Low study, medium sleep -> Fail
        [4, 4],   # Medium study, low sleep -> Fail
        [6, 7],   # High study, good sleep -> Pass
        [7, 8],   # High study, high sleep -> Pass
        [8, 6],   # High study, medium sleep -> Pass
        [5, 9],   # Medium study, high sleep -> Pass
        [1, 5],   # Very low study, low sleep -> Fail
        [9, 7],   # Very high study, good sleep -> Pass
        [3, 8],   # Low study, high sleep -> Borderline (Pass)
    ], dtype=np.float32)
    
    # Labels: 1 = Pass, 0 = Fail
    y = np.array([
        [0],  # Fail
        [0],  # Fail
        [0],  # Fail
        [1],  # Pass
        [1],  # Pass
        [1],  # Pass
        [1],  # Pass
        [0],  # Fail
        [1],  # Pass
        [1],  # Pass (good sleep compensates)
    ], dtype=np.float32)
    
    # Normalize
    X = X / 10.0
    
    # Convert to TensorFlow tensors
    # TensorFlow will automatically place these on GPU if available
    X_tensor = tf.constant(X)
    y_tensor = tf.constant(y)
    
    return X, y, X_tensor, y_tensor


def train_model_manual(model, X_train, y_train, epochs=10000, learning_rate=0.5):
    """
    Manual training loop to show the process clearly
    """
    # Define optimizer (handles weight updates)
    # SGD = Stochastic Gradient Descent (same principle as our NumPy version)
    optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate)
    
    # Define loss function
    # MSE = Mean Squared Error (same as NumPy version)
    loss_fn = tf.keras.losses.MeanSquaredError()
    
    print("Training on:", X_train.device)  # Shows if data is on GPU or CPU
    print()
    
    for epoch in range(epochs):
        # Perform one training step
        loss = model.train_step_manual(X_train, y_train, optimizer, loss_fn)
        
        # Track loss
        model.loss_history.append(float(loss))
        
        # Print progress
        if (epoch + 1) % 1000 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss:.6f}")


def train_model_builtin(model, X_train, y_train, epochs=10000, learning_rate=0.5):
    """
    Alternative: Use TensorFlow's built-in training (compile + fit)
    This is the more common way to train TensorFlow models
    """
    # Compile the model
    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=learning_rate),
        loss='mean_squared_error',
        metrics=['accuracy']
    )
    
    # Train the model
    history = model.fit(
        X_train, 
        y_train, 
        epochs=epochs, 
        verbose=0,  # Set to 1 to see progress bar
        batch_size=len(X_train)  # Use full batch (like our NumPy version)
    )
    
    model.loss_history = history.history['loss']
    
    # Print final results
    print(f"\nFinal Loss: {model.loss_history[-1]:.6f}")
    print(f"Final Accuracy: {history.history['accuracy'][-1]:.1%}")


def visualize_training(losses, title="Training Loss Over Time"):
    """Plot the training loss over time"""
    plt.figure(figsize=(10, 5))
    plt.plot(losses)
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('Loss (Mean Squared Error)')
    plt.grid(True)
    plt.savefig('training_loss_gpu.png')
    print(f"\nTraining loss plot saved as 'training_loss_gpu.png'")
    plt.show()
    plt.close()


def compare_weights_location(model):
    """
    Show where the model weights are stored (CPU vs GPU)
    """
    print("\n" + "=" * 60)
    print("WEIGHT LOCATIONS")
    print("=" * 60)
    
    # Check if GPU is available
    gpus = tf.config.list_physical_devices('GPU')
    default_device = "GPU:0" if gpus else "CPU:0"
    
    for variable in model.trainable_variables:
        # TensorFlow variables are placed on default device
        # Check the backing device
        try:
            device_spec = variable.device
            # Simplify the device string
            if '/GPU:' in device_spec:
                location = "GPU"
            else:
                location = "CPU"
        except:
            location = default_device
        
        print(f"{variable.name}: {location} - Shape: {variable.shape}")
    
    print(f"\nNote: All operations will use {default_device} by default")
    print()


def main():
    print("=" * 60)
    print("GPU-ACCELERATED NEURAL NETWORK (TensorFlow)")
    print("=" * 60)
    print("\nTask: Predict if a student will pass based on study & sleep hours\n")
    
    # Generate data
    X_np, y_np, X_tensor, y_tensor = generate_training_data()
    
    print("Training Data:")
    print("-" * 40)
    for i, (features, label) in enumerate(zip(X_np * 10, y_np)):
        result = "PASS" if label[0] == 1 else "FAIL"
        print(f"Student {i+1}: Studied {features[0]:.0f}h, Slept {features[1]:.0f}h -> {result}")
    
    # Create model
    print("\n" + "=" * 60)
    print("CREATING NEURAL NETWORK")
    print("=" * 60 + "\n")
    
    model = GPUNeuralNetwork(input_size=2, hidden_size=3, output_size=1)
    
    # Build the model by calling it once
    _ = model(X_tensor[:1])
    
    # Show model architecture
    print("Model Architecture:")
    model.summary()
    
    # Show where weights are stored
    compare_weights_location(model)
    
    # Train the model
    print("=" * 60)
    print("TRAINING THE NEURAL NETWORK")
    print("=" * 60 + "\n")
    
    # Method 1: Manual training (more educational)
    train_model_manual(model, X_tensor, y_tensor, epochs=10000, learning_rate=0.5)
    
    # Method 2: Built-in training (uncomment to use instead)
    # train_model_builtin(model, X_tensor, y_tensor, epochs=10000, learning_rate=0.5)
    
    # Visualize training
    visualize_training(model.loss_history, "GPU-Accelerated Training Loss")
    
    # Test predictions
    print("\n" + "=" * 60)
    print("TESTING PREDICTIONS")
    print("=" * 60 + "\n")
    
    predictions = model.predict(X_tensor, verbose=0)
    
    print("Predictions on training data:")
    print("-" * 40)
    for i, (features, actual, pred) in enumerate(zip(X_np * 10, y_np, predictions)):
        actual_result = "PASS" if actual[0] == 1 else "FAIL"
        pred_result = "PASS" if pred[0] > 0.5 else "FAIL"
        confidence = pred[0] if pred[0] > 0.5 else 1 - pred[0]
        print(f"Student {i+1}: Studied {features[0]:.0f}h, Slept {features[1]:.0f}h")
        print(f"  Actual: {actual_result}, Predicted: {pred_result} (confidence: {confidence:.1%})")
    
    # Test on new data
    print("\n" + "=" * 60)
    print("TESTING ON NEW DATA")
    print("=" * 60 + "\n")
    
    new_students = np.array([
        [4, 6],   # Medium study, medium sleep
        [8, 9],   # High study, high sleep
        [2, 4],   # Low study, low sleep
        [6, 5],   # High study, low sleep
    ], dtype=np.float32) / 10.0
    
    new_tensor = tf.constant(new_students)
    new_predictions = model.predict(new_tensor, verbose=0)
    
    for i, (features, pred) in enumerate(zip(new_students * 10, new_predictions)):
        pred_result = "PASS" if pred[0] > 0.5 else "FAIL"
        confidence = pred[0] if pred[0] > 0.5 else 1 - pred[0]
        print(f"New Student {i+1}: Studied {features[0]:.0f}h, Slept {features[1]:.0f}h")
        print(f"  Prediction: {pred_result} (confidence: {confidence:.1%})\n")
    
    # Performance comparison note
    print("=" * 60)
    print("PERFORMANCE NOTE")
    print("=" * 60)
    print("\nFor this tiny example:")
    print("  - CPU is actually faster (less overhead)")
    print("  - GPU shows benefits with larger datasets (1000s+ samples)")
    print("  - GPU excels with bigger networks (100s+ neurons)")
    print("\nBut the CODE is the same regardless of CPU/GPU!")
    print("TensorFlow automatically uses GPU when available.")
    print("=" * 60)


if __name__ == "__main__":
    main()
