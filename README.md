MNIST Digit Classifier (PyTorch MLP)

A small fully connected neural network, built from scratch in PyTorch, that classifies handwritten digits from the MNIST dataset. It reaches about 95% test accuracy.

I built this as my first PyTorch project to learn the full training workflow: data loading, model definition, the training loop, validation, and debugging.

Model
784 → 16 → 16 → 10
Input: a 28×28 grayscale image, flattened to 784 values
Two hidden layers of 16 neurons with ReLU activations
Output: 10 scores (logits), one per digit
Loss: CrossEntropyLoss (applies softmax internally, so the model outputs raw logits)
Optimizer: SGD with momentum
Training setup
Data split: 50,000 training / 10,000 validation images from the MNIST training set, plus the separate 10,000-image test set used only for the final evaluation
Overfit-one-batch test: before full training, I checked that the model can drive the loss near zero on a single batch, which confirms the model and training loop are wired correctly
Monitoring: training and validation loss curves each epoch, and accuracy measured with torchmetrics
Setting	Value
Batch size	100
Learning rate	0.01
Momentum	0.9
Epochs	10

Random seeds are fixed for the train/validation split and the model initialization, so runs are reproducible.

Results
Split	Accuracy
Test	~95%

To run the overfit-one-batch test instead of full training, set OVERFITTEST = True at the top of the script.

Next steps
Rewrite the model as an nn.Module class
Build a Vision Transformer and compare it against this MLP as a baseline
