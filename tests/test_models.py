"""模型结构与旧参数键兼容测试。"""

import torch

from distributed_watermark.models import FMNISTNetwork, ResNet, build_model


def test_fmnist_shape_and_legacy_keys():
    model = FMNISTNetwork()
    output = model(torch.randn(2, 1, 28, 28))
    assert output.shape == (2, 10)
    keys = set(model.state_dict())
    assert "model1.0.weight" in keys
    assert "model1.13.weight" in keys


def test_resnet_shape_and_legacy_keys():
    model = ResNet(18, num_classes=100)
    output = model(torch.randn(2, 3, 32, 32))
    assert output.shape == (2, 100)
    keys = set(model.state_dict())
    assert "conv1.weight" in keys
    assert "layer1.0.conv1.weight" in keys
    assert "linear.weight" in keys


def test_resnet50_cifar_shapes_and_bottleneck_keys():
    for dataset_name, num_classes in (("CIFAR10", 10), ("CIFAR100", 100)):
        model = build_model(dataset_name, num_classes, resnet_depth=50)
        output = model(torch.randn(2, 3, 32, 32))
        assert output.shape == (2, num_classes)
        keys = set(model.state_dict())
        assert "layer1.0.conv3.weight" in keys
        assert model.linear.in_features == 2048
