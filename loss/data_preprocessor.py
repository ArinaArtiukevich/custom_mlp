import numpy as np


def one_hot_encode(labels, num_classes):
    """
    Преобразование меток в one-hot кодировку
    """
    batch_size = labels.shape[0]
    one_hot = np.zeros((batch_size, num_classes))
    one_hot[np.arange(batch_size), labels] = 1
    return one_hot


def softmax(x):
    """
    Устойчивая реализация softmax
    """
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

