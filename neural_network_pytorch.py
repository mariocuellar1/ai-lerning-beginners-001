"""
GPU-Accelerated Neural Network with PyTorch
============================================
This example demonstrates the same neural network but using PyTorch,
which has excellent GPU support on Windows with NVIDIA GPUs.

Key differences from NumPy version:
- Automatic GPU acceleration (CUDA support)
- More efficient computation with optimized operations
- Easier to scale to larger networks
- Built-in automatic differentiation
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

# Check GPU availability
print("=" * 60)
print("GPU AVAILABILITY CHECK")
print("=" * 60)
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda if torch.cuda.is_available() else 'N/A'}")

if torch.cuda.is_available():
    print(f"GPU count: {torch.cuda.device_count()}")
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    device = torch.device("cuda")
    print(f"\n✅ Using GPU: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device("cpu")
    print("\n⚠️ No GPU found. Using CPU (which is fine for this small example).")
print("=" * 60 + "\n")

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)


class PyTorchNeuralNetwork(nn.Module):
    """
    A simple 2-layer neural network using PyTorch
    
    Architecture (same as NumPy/TensorFlow versions):
    - Input layer: 2 neurons (hours studied, hours slept)
    - Hidden layer: 3 neurons with sigmoid activation
    - Output layer: 1 neuron with sigmoid activation (probability of passing)
    
    PyTorch automatically handles:
    - GPU placement of operations
    - Automatic differentiation (backpropagation)
    - Optimized matrix operations
    """
    
    def __init__(self, input_size=2, hidden_size=3, output_size=1):
        super(PyTorchNeuralNetwork, self).__init__()
        
        # Define layers
        # nn.Linear = fully connected layer (like Dense in TensorFlow)
        # It includes weights and biases automatically
        self.hidden_layer = nn.Linear(input_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, output_size)
        
        # Activation function
        self.sigmoid = nn.Sigmoid()
        
        # Initialize weights (similar to our NumPy version)
        nn.init.normal_(self.hidden_layer.weight, mean=0.0, std=0.5)
        nn.init.zeros_(self.hidden_layer.bias)
        nn.init.normal_(self.output_layer.weight, mean=0.0, std=0.5)
        nn.init.zeros_(self.output_layer.bias)
        
        # Track losses for visualization
        self.loss_history = []
    
    def forward(self, x):
        """
        Forward pass: automatically runs on GPU if model is on GPU
        
        PyTorch operations (matmul, sigmoid, etc.) are GPU-accelerated
        if the model and data are on GPU.
        
        This method is called automatically when you do: model(input)
        """
        # Pass through hidden layer
        hidden = self.hidden_layer(x)
        hidden = self.sigmoid(hidden)
        
        # Pass through output layer
        output = self.output_layer(hidden)
        output = self.sigmoid(output)
        
        return output


def generate_training_data(device):
    """
    Generate the same training data as NumPy/TensorFlow versions
    
    Returns PyTorch tensors on the specified device (CPU or GPU)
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
    
    # Convert to PyTorch tensors and move to device (GPU or CPU)
    X_tensor = torch.from_numpy(X).to(device)
    y_tensor = torch.from_numpy(y).to(device)
    
    return X, y, X_tensor, y_tensor


def train_model(model, X_train, y_train, epochs=10000, learning_rate=0.5):
    """
    Training loop for PyTorch model
    
    PyTorch training process:
    1. Forward pass (predictions)
    2. Calculate loss
    3. Backward pass (compute gradients automatically)
    4. Update weights
    """
    # Define loss function
    # BCELoss = Binary Cross Entropy (good for binary classification)
    # We could also use MSELoss like in NumPy/TensorFlow versions
    criterion = nn.MSELoss()
    
    # Define optimizer (handles weight updates)
    # SGD = Stochastic Gradient Descent (same as NumPy/TensorFlow versions)
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    
    print(f"Training on: {next(model.parameters()).device}")
    print(f"Data on: {X_train.device}\n")
    
    for epoch in range(epochs):
        # Zero the gradients (PyTorch accumulates gradients by default)
        optimizer.zero_grad()
        
        # Forward pass
        predictions = model(X_train)
        
        # Calculate loss
        loss = criterion(predictions, y_train)
        
        # Backward pass (automatic differentiation!)
        # PyTorch automatically computes all gradients
        loss.backward()
        
        # Update weights
        optimizer.step()
        
        # Track loss
        model.loss_history.append(loss.item())
        
        # Print progress
        if (epoch + 1) % 1000 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss.item():.6f}")


def visualize_training(losses, title="Training Loss Over Time"):
    """Plot the training loss over time"""
    plt.figure(figsize=(10, 5))
    plt.plot(losses)
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('Loss (Mean Squared Error)')
    plt.grid(True)
    plt.savefig('training_loss_pytorch.png')
    print(f"\nTraining loss plot saved as 'training_loss_pytorch.png'")
    plt.show()
    plt.close()


def show_model_location(model):
    """
    Show where the model parameters are stored (CPU vs GPU)
    """
    print("\n" + "=" * 60)
    print("MODEL PARAMETER LOCATIONS")
    print("=" * 60)
    
    device_name = next(model.parameters()).device
    location = "GPU" if device_name.type == "cuda" else "CPU"
    
    for name, param in model.named_parameters():
        print(f"{name}: {location} - Shape: {param.shape}")
    
    print(f"\nAll model parameters are on: {device_name}")
    print("=" * 60 + "\n")


def main():
    print("=" * 60)
    print("GPU-ACCELERATED NEURAL NETWORK (PyTorch)")
    print("=" * 60)
    print("\nTask: Predict if a student will pass based on study & sleep hours\n")
    
    # Generate data
    X_np, y_np, X_tensor, y_tensor = generate_training_data(device)
    
    print("Training Data:")
    print("-" * 40)
    for i, (features, label) in enumerate(zip(X_np * 10, y_np)):
        result = "PASS" if label[0] == 1 else "FAIL"
        print(f"Student {i+1}: Studied {features[0]:.0f}h, Slept {features[1]:.0f}h -> {result}")
    
    # Create model and move to device (GPU or CPU)
    print("\n" + "=" * 60)
    print("CREATING NEURAL NETWORK")
    print("=" * 60 + "\n")
    
    model = PyTorchNeuralNetwork(input_size=2, hidden_size=3, output_size=1)
    model = model.to(device)  # Move model to GPU if available
    
    # Show model architecture
    print("Model Architecture:")
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Show where model is stored
    show_model_location(model)
    
    # Train the model
    print("=" * 60)
    print("TRAINING THE NEURAL NETWORK")
    print("=" * 60 + "\n")
    
    train_model(model, X_tensor, y_tensor, epochs=10000, learning_rate=0.5)
    
    # Visualize training
    visualize_training(model.loss_history, "PyTorch GPU-Accelerated Training Loss")
    
    # Test predictions
    print("\n" + "=" * 60)
    print("TESTING PREDICTIONS")
    print("=" * 60 + "\n")
    
    # Set model to evaluation mode (not necessary for this simple model, but good practice)
    model.eval()
    
    with torch.no_grad():  # Don't compute gradients during inference
        predictions = model(X_tensor).cpu().numpy()  # Move back to CPU for display
    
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
    
    new_tensor = torch.from_numpy(new_students).to(device)
    
    with torch.no_grad():
        new_predictions = model(new_tensor).cpu().numpy()
    
    for i, (features, pred) in enumerate(zip(new_students * 10, new_predictions)):
        pred_result = "PASS" if pred[0] > 0.5 else "FAIL"
        confidence = pred[0] if pred[0] > 0.5 else 1 - pred[0]
        print(f"New Student {i+1}: Studied {features[0]:.0f}h, Slept {features[1]:.0f}h")
        print(f"  Prediction: {pred_result} (confidence: {confidence:.1%})\n")
    
    # GPU performance note
    print("=" * 60)
    print("GPU ACCELERATION INFO")
    print("=" * 60)
    if torch.cuda.is_available():
        print(f"\n✅ Model trained on GPU: {torch.cuda.get_device_name(0)}")
        print(f"   GPU Memory Used: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
        print(f"   GPU Memory Cached: {torch.cuda.memory_reserved(0) / 1024**2:.2f} MB")
    else:
        print("\n⚠️ Model trained on CPU")
    
    print("\nFor this tiny example:")
    print("  - Dataset: 10 samples")
    print("  - Network: Only 13 total parameters")
    print("  - GPU overhead > computation time")
    print("\nGPU benefits appear with:")
    print("  - Larger datasets (1000s+ samples)")
    print("  - Bigger networks (1000s+ parameters)")
    print("  - Batch processing")
    print("  - Image/video processing")
    print("\nBut the CODE works identically on CPU or GPU!")
    print("=" * 60)


if __name__ == "__main__":
    main()
