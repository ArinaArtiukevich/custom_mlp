import numpy as np

from model.layer import Layer


class Tanh(Layer):
    def __init__(self, epsilon=1e-10):
        super().__init__()
        self.output = None
        self.epsilon = epsilon

    def forward(self, x):
        """
        Прямое распространение для Tanh

        Args:
            x: входной тензор

        Returns:
            выходной тензор той же формы, значения в диапазоне (-1, 1)
        """

        tanh = (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))
        self.output = np.clip(tanh, -1 + self.epsilon, 1 - self.epsilon)

        return self.output

    def backward(self, grad_output):
        """
        Обратное распространение для Tanh

        Args:
            grad_output: градиент от следующего слоя

        Returns:
            градиент для предыдущего слоя
        """
        d_tanh = 1 - self.output ** 2
        grad_input = d_tanh * grad_output

        return grad_input
