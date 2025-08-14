import numpy as np

from loss.data_preprocessor import softmax, one_hot_encode


class CrossEntropyLoss:
    def __init__(self, epsilon=1e-10):
        self.epsilon = epsilon
        self.predictions = None
        self.targets = None


    def forward(self, predictions, targets):
        """
        Вычисление Cross-Entropy Loss

        Args:
            predictions: предсказания модели (batch_size, num_classes)
            targets: истинные метки класса (batch_size,)

        Returns:
            значение функции потерь
        """
        self.predictions = predictions
        self.targets = targets

        softmax_pred = softmax(predictions)

        batch_size = predictions.shape[0]
        one_hot_targets = one_hot_encode(targets, predictions.shape[1])
        softmax_pred = np.clip(softmax_pred, self.epsilon, 1 - self.epsilon)
        loss = -np.sum(one_hot_targets * np.log(softmax_pred)) / batch_size

        return loss

    def backward(self):
        """
        Вычисление градиента Cross-Entropy Loss

        Returns:
            градиент по предсказаниям
        """
        batch_size = self.predictions.shape[0]
        grad = softmax(self.predictions) - one_hot_encode(self.targets, self.predictions.shape[1])
        grad /= batch_size

        return grad

