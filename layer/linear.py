import numpy as np

from model.layer import Layer


class Linear(Layer):
    def __init__(self, input_size, output_size, bias=True):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.use_bias = bias

        self.weight = self._get_weights(self.input_size, self.output_size, method='he')

        if self.use_bias:
            self.bias = np.zeros((1, self.output_size))
        else:
            self.bias = None

        self.input = None
        self.grad_weight = None
        self.grad_bias = None

    def forward(self, x):
        """
        Прямое распространение для линейного слоя

        Args:
            x: входной тензор формы (batch_size, input_size)

        Returns:
            выходной тензор формы (batch_size, output_size)
        """

        self.input = x

        output = self.input @ self.weight

        if self.use_bias:
            output += self.bias

        return output

    def backward(self, grad_output):
        """
        Обратное распространение для линейного слоя

        Args:
            grad_output: градиент от следующего слоя формы (batch_size, output_size)

        Returns:
            градиент для предыдущего слоя формы (batch_size, input_size)
        """

        grad_input = grad_output @ self.weight.T

        self.grad_weight = self.input.T @ grad_output

        if self.use_bias:
            self.grad_bias = np.sum(grad_output, axis=0, keepdims=True)

        return grad_input

    def update_weights(self, learning_rate=0.01):
        """
        Обновление весов с помощью градиентного спуска
        """
        if self.grad_weight is not None:
            self.weight -= learning_rate * self.grad_weight

        if self.use_bias and self.grad_bias is not None:
            self.bias -= learning_rate * self.grad_bias

    def _get_weights(self, input_size, output_size, method: str = 'random'):
        if method == 'xavier':
            std = np.sqrt(2.0 / (input_size + output_size))
            return np.random.normal(0, std, size=(input_size, output_size))
        elif method == 'he':
            std = np.sqrt(2.0 / input_size)
            return np.random.normal(0, std, size=(input_size, output_size))
        elif method == 'ones':
            return np.ones((input_size, output_size))
        else:
            return np.random.randn(input_size, output_size) * 0.01
