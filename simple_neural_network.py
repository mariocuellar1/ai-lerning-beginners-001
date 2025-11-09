"""
Simple Neural Network Example
==============================
This example demonstrates a basic neural network that learns to predict
whether a student will pass an exam based on hours studied and hours slept.
"""

import numpy as np
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(42)


class SimpleNeuralNetwork:
    """
    A simple 2-layer neural network (1 hidden layer)
    
    Architecture:
    - Input layer: 2 neurons (hours studied, hours slept)
    - Hidden layer: 3 neurons
    - Output layer: 1 neuron (probability of passing)
    """
    
    def __init__(self, input_size=2, hidden_size=3, output_size=1):
        # Initialize weights with small random values
        # weights_input_hidden: connects input layer to hidden layer
        self.weights_input_hidden = np.random.randn(input_size, hidden_size) * 0.5
        self.bias_hidden = np.zeros((1, hidden_size))
        
        # weights_hidden_output: connects hidden layer to output layer
        self.weights_hidden_output = np.random.randn(hidden_size, output_size) * 0.5
        self.bias_output = np.zeros((1, output_size))
        
        # Store for tracking
        self.losses = []
    
    def sigmoid(self, x):
        """Activation function: maps any value to range (0, 1)"""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def sigmoid_derivative(self, x):
        """Derivative of sigmoid function for backpropagation"""
        return x * (1 - x)
    
    def forward(self, X):
        """
        Forward propagation: pass inputs through the network
        
        Steps:
        1. Calculate hidden layer activation
        2. Apply activation function (sigmoid)
        3. Calculate output layer activation
        4. Apply activation function to get final output
        """
        # Hidden layer
        self.hidden_input = np.dot(X, self.weights_input_hidden) + self.bias_hidden
        self.hidden_output = self.sigmoid(self.hidden_input)
        
        # Output layer
        self.final_input = np.dot(self.hidden_output, self.weights_hidden_output) + self.bias_output
        self.final_output = self.sigmoid(self.final_input)
        
        return self.final_output
    
    def backward(self, X, y, output, learning_rate=0.1):
        """
        Backpropagation: adjust weights based on error
        
        Steps:
        1. Calculate output error
        2. Calculate how much each weight contributed to error
        3. Update weights to reduce error
        """
        # Calculate error
        output_error = y - output
        
        # Calculate gradients for output layer
        output_delta = output_error * self.sigmoid_derivative(output)
        
        # Calculate error for hidden layer
        hidden_error = output_delta.dot(self.weights_hidden_output.T)
        hidden_delta = hidden_error * self.sigmoid_derivative(self.hidden_output)
        
        # Update weights and biases
        self.weights_hidden_output += self.hidden_output.T.dot(output_delta) * learning_rate
        self.bias_output += np.sum(output_delta, axis=0, keepdims=True) * learning_rate
        
        self.weights_input_hidden += X.T.dot(hidden_delta) * learning_rate
        self.bias_hidden += np.sum(hidden_delta, axis=0, keepdims=True) * learning_rate
    
    def train(self, X, y, epochs=10000, learning_rate=0.1):
        """Train the neural network"""
        for epoch in range(epochs):
            # Forward pass
            output = self.forward(X)
            
            # Backward pass
            self.backward(X, y, output, learning_rate)
            
            # Calculate loss (Mean Squared Error)
            loss = np.mean((y - output) ** 2)
            self.losses.append(loss)
            
            # Print progress
            if (epoch + 1) % 1000 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss:.6f}")
    
    def predict(self, X):
        """Make predictions on new data"""
        return self.forward(X)


def generate_training_data():
    """
    Generate synthetic training data
    
    Features:
    - Hours studied (0-10)
    - Hours slept (4-10)
    
    Label:
    - 1 if student passes (studied >= 5 OR slept >= 7)
    - 0 if student fails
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
    ])
    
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
    ])
    
    return X, y


def normalize_data(X):
    """Normalize input data to range [0, 1] for better training"""
    return X / 10.0  # Divide by max value (10 hours)


def visualize_training(losses):
    """Plot the training loss over time"""
    plt.figure(figsize=(10, 5))
    plt.plot(losses)
    plt.title('Training Loss Over Time')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (Mean Squared Error)')
    plt.grid(True)
    plt.savefig('training_loss.png')
    print("\nTraining loss plot saved as 'training_loss.png'")
    #plt.show()  # Display the plot interactively
    plt.close()


def main():
    print("=" * 60)
    print("SIMPLE NEURAL NETWORK EXAMPLE")
    print("=" * 60)
    print("\nTask: Predict if a student will pass based on study & sleep hours\n")
    
    # Generate and prepare data
    X, y = generate_training_data()
    X_normalized = normalize_data(X)
    
    print("Training Data:")
    print("-" * 40)
    for i, (features, label) in enumerate(zip(X, y)):
        result = "PASS" if label[0] == 1 else "FAIL"
        print(f"Student {i+1}: Studied {features[0]}h, Slept {features[1]}h -> {result}")
    
    # Create and train the neural network
    print("\n" + "=" * 60)
    print("TRAINING THE NEURAL NETWORK")
    print("=" * 60 + "\n")
    
    nn = SimpleNeuralNetwork(input_size=2, hidden_size=3, output_size=1)
    nn.train(X_normalized, y, epochs=10000, learning_rate=0.1)
    
    # Visualize training progress
    visualize_training(nn.losses)
    
    # Test the trained network
    print("\n" + "=" * 60)
    print("TESTING PREDICTIONS")
    print("=" * 60 + "\n")
    
    # Test on training data
    predictions = nn.predict(X_normalized)
    
    print("Predictions on training data:")
    print("-" * 40)
    for i, (features, actual, pred) in enumerate(zip(X, y, predictions)):
        actual_result = "PASS" if actual[0] == 1 else "FAIL"
        pred_result = "PASS" if pred[0] > 0.5 else "FAIL"
        confidence = pred[0] if pred[0] > 0.5 else 1 - pred[0]
        print(f"Student {i+1}: Studied {features[0]}h, Slept {features[1]}h")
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
    ])
    
    new_predictions = nn.predict(normalize_data(new_students))
    
    for i, (features, pred) in enumerate(zip(new_students, new_predictions)):
        pred_result = "PASS" if pred[0] > 0.5 else "FAIL"
        confidence = pred[0] if pred[0] > 0.5 else 1 - pred[0]
        print(f"New Student {i+1}: Studied {features[0]}h, Slept {features[1]}h")
        print(f"  Prediction: {pred_result} (confidence: {confidence:.1%})\n")


if __name__ == "__main__":
    main()
