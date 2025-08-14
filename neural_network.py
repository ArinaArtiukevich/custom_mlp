from typing import List, Tuple

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from activation.relu import ReLU
from data.data_loader import DataLoader
from layer.batch_normalization import BatchNorm
from layer.dropout import Dropout
from layer.linear import Linear
from layer.sequential import Sequential
from loss.cross_entropy import CrossEntropyLoss
from loss.data_preprocessor import softmax
from optimizer.adam import Adam


class NeuralNetwork:
    def __init__(self, batch_size: int = 32, epochs: int = 10):
        self.model = Sequential(
            Linear(784, 512),
            BatchNorm(512),
            ReLU(),
            Dropout(0.4),
            Linear(512, 128),
            BatchNorm(128),
            ReLU(),
            Dropout(0.2),
            Linear(128, 10)
        )
        self.loss_func = CrossEntropyLoss()
        self.optimizer = Adam(learning_rate=0.001)
        self.batch_size = batch_size
        self.epochs = epochs

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.model.forward(x)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return self.model.backward(grad_output)

    def train(self, dataset: List[Tuple[np.ndarray, int]]) -> Tuple['NeuralNetwork', List[float]]:
        dataloader = DataLoader(data=dataset, batch_size=self.batch_size, shuffle=True)
        losses = []
        for epoch in range(self.epochs):
            print(f"Epoch: {epoch + 1} of {self.epochs}")
            epoch_loss = 0.0
            self.model.train()
            for batch_x, batch_y in dataloader:

                self.optimizer.zero_grad(self.get_trainable_layers())
                predictions = self.model.forward(batch_x)
                loss = self.loss_func.forward(predictions, batch_y)
                epoch_loss += loss
                grad = self.loss_func.backward()
                self.model.backward(grad)

                trainable_layers = self.get_trainable_layers()
                for idx, layer in enumerate(trainable_layers):
                    self.optimizer.update(layer, f"layer_{idx}")

            avg_loss = epoch_loss / len(dataloader)
            losses.append(avg_loss)
            print(f"Epoch {epoch + 1} Loss: {avg_loss:.4f}")

        return self, losses

    def eval(self):
        self.model.eval()

    def get_trainable_layers(self):
        trainable_layers = []
        for layer in self.model.layers:
            if hasattr(layer, 'update_weights'):
                trainable_layers.append(layer)
        return trainable_layers

    def predict(self, x: np.ndarray) -> np.ndarray:
        self.eval()
        output = self.forward(x)
        probs = softmax(output)
        return np.argmax(probs, axis=1)


def plot_loss(losses: List[float], save_path: str = 'loss_plot.png'):
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(losses) + 1), losses, marker='o', linestyle='-', label='Training Loss')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()


def create_submission(predictions, output_file='submission.csv'):
    submission = pd.DataFrame({
        'ImageId': np.arange(1, len(predictions) + 1),
        'Label': predictions
    })
    submission.to_csv(output_file, index=False)


if __name__ == "__main__":
    np.random.seed(42)
    data_path = '/Users/arynaartsiukevich/PycharmProjects/custom_mlp/input/digit-recognizer/'
    train_dataset = list(zip(
        pd.read_csv(data_path + 'train.csv')
        .drop('label', axis=1).values / 255.0,
        pd.read_csv(data_path + 'train.csv')['label'].values
    ))
    test_data = pd.read_csv(data_path + 'test.csv').values / 255.0
    network = NeuralNetwork(batch_size=32, epochs=10)
    network, losses = network.train(train_dataset)

    test_predictions = network.predict(test_data)
    create_submission(test_predictions)
    plot_loss(losses)
