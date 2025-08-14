import numpy as np

from model.layer import Layer


class Dropout(Layer):
    def __init__(self, dropout_rate=0.5):
        super().__init__()
        self.dropout_rate = dropout_rate
        self.mask = None

    def forward(self, x):
        """
        Прямое распространение для Dropout

        Args:
            x: входной тензор

        Returns:
            выходной тензор с примененным dropout (в режиме обучения)
        """
        if self.training:
            self.mask = (np.random.rand(*x.shape) > self.dropout_rate).astype(float)
            output = x * self.mask / (1.0 - self.dropout_rate)
        else:
            self.mask = None
            output = x

        return output

    def backward(self, grad_output):
        """
        Обратное распространение для Dropout

        Args:
            grad_output: градиент от следующего слоя

        Returns:
            градиент для предыдущего слоя
        """
        if self.training:
            grad_input = grad_output * self.mask / (1 - self.dropout_rate)
        else:
            grad_input = grad_output

        return grad_input