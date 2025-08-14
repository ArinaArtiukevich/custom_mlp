import numpy as np

from layer.dropout import Dropout

dropout = Dropout(dropout_rate=0.5)

# Тестовые данные
x_test = np.ones((100, 10), dtype=np.float32)
#
# Тест в режиме обучения
dropout.train()
output_train = dropout.forward(x_test)
#
print(f"Режим обучения:")
print(f"Input mean: {x_test.mean():.3f}")
print(f"Output mean: {output_train.mean():.3f}")
print(f"Proportion of zeros: {(output_train == 0).mean():.3f}")
#
# Проверим, что часть нейронов "выключена"
zeros_ratio = (output_train == 0).mean()
expected_zeros = 0.5  # dropout_rate
assert abs(zeros_ratio - expected_zeros) < 0.1, f"Неправильная доля нулевых значений: {zeros_ratio}"
#
# Проверим масштабирование
assert abs(output_train.mean() - x_test.mean()) < 0.1, "Неправильное масштабирование в режиме обучения"
#
# Тест в режиме инференса
dropout.eval()
output_eval = dropout.forward(x_test)
#
print(f"\nРежим инференса:")
print(f"Output mean: {output_eval.mean():.3f}")
print(f"Proportion of zeros: {(output_eval == 0).mean():.3f}")
#
# В режиме инференса все значения должны остаться
assert np.allclose(output_eval, x_test), "В режиме инференса выход должен совпадать с входом"
#
# Тест backward pass
dropout.train()
output_train = dropout.forward(x_test)
grad_output = np.ones_like(output_train)
grad_input = dropout.backward(grad_output)
#
print(f"\nGradient test:")
print(f"Grad input shape: {grad_input.shape}")
print(f"Grad input mean: {grad_input.mean():.3f}")
#
assert grad_input.shape == x_test.shape, "Неправильная форма градиента"
#
print("✅ Dropout тест пройден успешно!")
#