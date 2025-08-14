import numpy as np

from loss.cross_entropy import CrossEntropyLoss

print("🔥 Тестирование CrossEntropyLoss...")
ce_loss = CrossEntropyLoss()
#
# Тестовые данные
predictions = np.array([[2.0, 1.0, 0.1], [1.0, 3.0, 0.2]], dtype=np.float32)
targets = np.array([0, 1], dtype=np.int32)
#
print(f"Predictions: \n{predictions}")
print(f"Targets: {targets}")
#
# Forward pass
loss_value = ce_loss.forward(predictions, targets)
print(f"CrossEntropy Loss: {loss_value:.4f}")
#
# Проверим, что loss положительный
assert loss_value > 0, "CrossEntropy loss должен быть положительным"
#
# Backward pass
grad = ce_loss.backward()
print(f"Gradient shape: {grad.shape}")
print(f"Gradient: \n{grad}")
#
# Проверим форму градиента
assert grad.shape == predictions.shape, "Неправильная форма градиента CrossEntropy"
#
# Проверим, что сумма градиентов по классам равна 0 (свойство softmax)
assert np.allclose(grad.sum(axis=1), 0, atol=1e-6), "Сумма градиентов по классам должна быть 0"
#
print("✅ CrossEntropyLoss тест пройден!")
