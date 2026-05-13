models = {
    "CNN": 85.99,
    "ResNet50": 93.29,
    "EfficientNet-B0": 93.88,
    "Vision Transformer": 92.79
}

for model, acc in models.items():

    print(f"{model}: {acc}%")
