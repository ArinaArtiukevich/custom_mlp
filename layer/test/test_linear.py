import numpy as np

from layer.linear import Linear

linear = Linear(input_size=3, output_size=2, bias=True)
# Проверим форму весов
assert linear.weight.shape == (3, 2), f"Неправильная форма весов: {linear.weight.shape}"
assert linear.bias.shape == (2,), f"Неправильная форма bias: {linear.bias.shape}"
#
print(f"Веса: \n{linear.weight}")
print(f"Bias: {linear.bias}")
#
# Тестовые данные
batch_size = 4
x_test = np.random.randn(batch_size, 3).astype(np.float32)
#
# Forward pass
output = linear.forward(x_test)
expected_shape = (batch_size, 2)
#
print(f"Input shape: {x_test.shape}")
print(f"Output shape: {output.shape}")
print(f"Expected shape: {expected_shape}")
#
assert output.shape == expected_shape, f"Неправильная форма выхода: {output.shape}"
#
# Backward pass
grad_output = np.random.randn(*output.shape).astype(np.float32)
grad_input = linear.backward(grad_output)
#
print(f"Gradient input shape: {grad_input.shape}")
print(f"Gradient weight shape: {linear.grad_weight.shape}")
print(f"Gradient bias shape: {linear.grad_bias.shape}")
#
# Проверим формы градиентов
assert grad_input.shape == x_test.shape, "Неправильная форма градиента по входу"
assert linear.grad_weight.shape == linear.weight.shape, "Неправильная форма градиента по весам"
assert linear.grad_bias.shape == linear.bias.shape, "Неправильная форма градиента по bias"
#
print("✅ Linear тест пройден успешно!")
#