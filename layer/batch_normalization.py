import numpy as np

from model.layer import Layer


class BatchNorm(Layer):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum

        self.gamma = np.ones((1, self.num_features))
        self.beta = np.zeros((1, self.num_features))

        self.running_mean = np.zeros((1, self.num_features))
        self.running_var = np.ones((1, self.num_features))

        self.batch_mean = None
        self.batch_var = None
        self.normalized = None
        self.input = None
        self.grad_gamma = None
        self.grad_beta = None

    def forward(self, x):
        """
        Прямое распространение для Batch Normalization

        Args:
            x: входной тензор формы (batch_size, num_features)

        Returns:
            нормализованный выходной тензор той же формы
        """
        self.input = x

        if self.training:
            self.batch_mean = np.mean(x, axis=0)
            self.batch_var = np.var(x, axis=0)

            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * self.batch_mean
            self.running_var = self.momentum * self.running_var +  (1 - self.momentum)* self.batch_var

            mean = self.batch_mean
            var = self.batch_var
        else:
            mean = self.running_mean
            var = self.running_var

        self.normalized = (x - mean) / np.sqrt(var + self.eps)

        output = self.gamma * self.normalized + self.beta

        return output

    def backward(self, grad_output):
        """
        Обратное распространение для Batch Normalization
        """
        N = self.input.shape[0]

        self.grad_gamma = np.sum(grad_output * self.normalized, axis=0, keepdims=True)
        self.grad_beta = np.sum(grad_output, axis=0, keepdims=True)

        std_inv = 1.0 / np.sqrt(self.batch_var + self.eps)

        grad_normalized = grad_output * self.gamma
        grad_var = np.sum(grad_normalized * (self.input - self.batch_mean) * -0.5 * std_inv ** 3, axis=0, keepdims=True)
        grad_mean = np.sum(grad_normalized * -std_inv, axis=0, keepdims=True)

        grad_input = grad_normalized * std_inv + grad_var * 2.0 * (self.input - self.batch_mean) / N + grad_mean / N
        return grad_input

    def update_weights(self, learning_rate=0.01):
        """
        Обновление параметров
        """
        if self.grad_gamma is not None:
            self.gamma -= learning_rate * self.grad_gamma

        if self.grad_beta is not None:
            self.beta -= learning_rate * self.grad_beta
