import numpy as np

from loss.data_preprocessor import softmax, one_hot_encode

print("\n🎯 Тестирование Softmax...")
x_softmax = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]], dtype=np.float32)
softmax_output = softmax(x_softmax)
#
print(f"Input: \n{x_softmax}")
print(f"Softmax output: \n{softmax_output}")
#
# Проверим, что сумма вероятностей равна 1
assert np.allclose(softmax_output.sum(axis=1), 1.0), "Сумма softmax должна быть равна 1"
#
# Проверим, что все значения положительные
assert np.all(softmax_output > 0), "Все значения softmax должны быть положительными"
assert np.all(softmax_output < 1), "Все значения softmax должны быть меньше 1"
#
print("✅ Softmax тест пройден!")
#
# Тест one-hot encoding
print("\n🏷️ Тестирование One-hot encoding...")
labels = np.array([0, 2, 1, 0])
one_hot = one_hot_encode(labels, num_classes=3)
#
print(f"Labels: {labels}")
print(f"One-hot: \n{one_hot}")
#
# Проверим форму
assert one_hot.shape == (4, 3), "Неправильная форма one-hot кодировки"
#
# Проверим, что каждая строка содержит ровно одну единицу
assert np.all(one_hot.sum(axis=1) == 1), "Каждая строка должна содержать ровно одну единицу"
#
print("✅ One-hot encoding тест пройден!")
#
