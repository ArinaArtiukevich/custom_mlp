import numpy as np

from loss.MSE import MSELoss

print("\n📊 Тестирование MSELoss...")
mse_loss = MSELoss()
#
# Тестовые данные для регрессии
predictions_reg = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
targets_reg = np.array([[1.5, 2.5], [2.5, 3.5]], dtype=np.float32)
#
print(f"Predictions: \n{predictions_reg}")
print(f"Targets: \n{targets_reg}")
#
# Forward pass
mse_value = mse_loss.forward(predictions_reg, targets_reg)
print(f"MSE Loss: {mse_value:.4f}")
#
# Проверим, что loss положительный
assert mse_value >= 0, "MSE loss должен быть неотрицательным"
#
# Backward pass
grad_mse = mse_loss.backward()
print(f"MSE Gradient shape: {grad_mse.shape}")
print(f"MSE Gradient: \n{grad_mse}")
#
# Проверим форму градиента
assert grad_mse.shape == predictions_reg.shape, "Неправильная форма градиента MSE"
#
print("✅ MSELoss тест пройден!")
