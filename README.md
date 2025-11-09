# Simple Neural Network Example

## Overview
This is a beginner-friendly neural network implementation that predicts whether a student will pass an exam based on two factors:
- Hours studied
- Hours slept

## How It Works

### 1. **Neural Network Architecture**

```
Input Layer (2 neurons)     Hidden Layer (3 neurons)     Output Layer (1 neuron)
┌─────────────────┐         ┌──────────────────┐         ┌─────────────┐
│  Hours Studied  │─────────│                  │─────────│             │
│                 │    ┌────│   Neuron 1       │────┐    │  Pass/Fail  │
└─────────────────┘    │    │                  │    │    │ Probability │
                       │    ├──────────────────┤    │    │             │
┌─────────────────┐    │    │   Neuron 2       │────┤    │  (0 to 1)   │
│  Hours Slept    │────┼────│                  │    │    │             │
│                 │    │    ├──────────────────┤    └────│             │
└─────────────────┘    └────│   Neuron 3       │─────────│             │
                            │                  │         └─────────────┘
                            └──────────────────┘
```

### 2. **Key Concepts**

#### **Neurons (Nodes)**
- Each neuron receives inputs, processes them, and produces an output
- Processing involves: multiplying inputs by weights, adding bias, applying activation function

#### **Weights**
- Numbers that determine how much influence each input has
- Start as random values and get adjusted during training
- Think of them as "importance multipliers"

#### **Bias**
- Allows the neuron to shift its output
- Helps the network fit the data better

#### **Activation Function (Sigmoid)**
- Converts any number to a value between 0 and 1
- Formula: `σ(x) = 1 / (1 + e^(-x))`
- Useful for representing probabilities

### 3. **Training Process**

#### **Forward Propagation**
1. Input data flows through the network
2. Each layer calculates: `output = sigmoid(inputs × weights + bias)`
3. Final output is the prediction

#### **Backward Propagation**
1. Calculate error: `error = actual - predicted`
2. Determine how much each weight contributed to the error
3. Adjust weights to reduce error (gradient descent)
4. Repeat thousands of times

#### **Learning**
- The network "learns" by adjusting weights to minimize errors
- Over many iterations (epochs), it discovers patterns in the data

### 4. **How It Makes Predictions**

1. **Input**: Student studied 7 hours, slept 8 hours → `[7, 8]`
2. **Normalize**: Divide by 10 → `[0.7, 0.8]`
3. **Hidden Layer**: 
   - Each neuron calculates: `sum = (0.7 × weight1) + (0.8 × weight2) + bias`
   - Apply sigmoid to get 3 hidden values
4. **Output Layer**: 
   - Combines hidden values: `sum = (hidden1 × weight1) + (hidden2 × weight2) + (hidden3 × weight3) + bias`
   - Apply sigmoid to get final probability (e.g., 0.85 = 85% chance of passing)
5. **Decision**: If probability > 0.5 → PASS, else → FAIL

## Running the Code

### Prerequisites
```bash
pip install numpy matplotlib
```

### Execute
```bash
python simple_neural_network.py
```

### Output
- Training progress (loss decreasing over time)
- Predictions on training data
- Predictions on new test cases
- A plot showing how the network learned (`training_loss.png`)

## What You'll Learn

1. **How neural networks process information** (forward propagation)
2. **How they learn from mistakes** (backpropagation)
3. **Why we use activation functions** (non-linearity)
4. **How weights and biases work together** (pattern recognition)
5. **The training process** (gradient descent)

## Example Output

```
Student 1: Studied 7h, Slept 8h
  Prediction: PASS (confidence: 95.2%)

Student 2: Studied 2h, Slept 4h
  Prediction: FAIL (confidence: 89.1%)
```

## Mathematical Intuition

**What's happening mathematically?**

The network learns a function: `f(study_hours, sleep_hours) → pass_probability`

Through training, it discovers that:
- More study hours → higher pass probability
- More sleep hours → higher pass probability
- Both factors matter, but can compensate for each other

The weights encode this knowledge numerically!

## Next Steps

To deepen your understanding:
1. Change the number of hidden neurons (try 5 or 10)
2. Modify the learning rate (try 0.1 or 1.0)
3. Add more training examples
4. Try different activation functions (ReLU, tanh)
5. Add more input features (attendance, previous grades, etc.)
