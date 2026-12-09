"""Single-channel MSTAR classifiers with checkpoint-bound input normalization."""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import mobilenet_v3_large, resnet18, swin_t
from torchvision.models.vgg import cfgs, make_layers
from torchvision.transforms.functional import center_crop


class AConvNet(nn.Sequential):
    """Five-convolution AConvNet with an optional legacy center crop."""

    def __init__(self, num_classes, *, center_crop_size=None):
        super().__init__(
            nn.Conv2d(1, 16, 5), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 5), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 6), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 5), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Conv2d(128, num_classes, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten(1),
        )
        self.center_crop_size = center_crop_size
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
                nn.init.constant_(layer.bias, 0.1)
        nn.init.zeros_(self[-3].bias)

    def forward(self, images):
        if self.center_crop_size is not None:
            images = center_crop(images, [self.center_crop_size] * 2)
        return super().forward(images)


def mobilenet_v1(num_classes):
    layers = [nn.Conv2d(1, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True)]
    channels = 32
    for width, stride in [(64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2),
                          *[(512, 1)] * 5, (1024, 2), (1024, 1)]:
        layers.extend([
            nn.Conv2d(channels, channels, 3, stride=stride, padding=1, groups=channels),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
            nn.Conv2d(channels, width, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
        ])
        channels = width
    head = nn.Linear(channels, num_classes)
    model = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(1), head)
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.kaiming_normal_(layer.weight, mode='fan_out')
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    nn.init.normal_(head.weight, std=0.01)
    nn.init.zeros_(head.bias)
    return model


class Vgg19Mstar(nn.Module):
    """VGG19 with grayscale input and a classifier for the native 128px chips."""

    def __init__(self, num_classes):
        super().__init__()
        self.features = make_layers(cfgs['E'])
        self.features[0] = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Linear(512 * 4 * 4, 4096), nn.ReLU(True), nn.Dropout(),
            nn.Linear(4096, 4096), nn.ReLU(True), nn.Dropout(),
            nn.Linear(4096, num_classes),
        )
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, 0, 0.01)
                nn.init.zeros_(layer.bias)

    def forward(self, images):
        return self.classifier(self.avgpool(self.features(images)).flatten(1))


def build_mstar_classifier(architecture, num_classes, image_size):
    if architecture == 'torchvision_resnet18_gray_mstar':
        backbone = resnet18(weights=None, num_classes=num_classes)
        backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        return backbone
    if architecture == 'aconvnet_gray_mstar':
        return AConvNet(num_classes, center_crop_size=88)
    if architecture == 'aconvnet_gap128_gray_mstar':
        return AConvNet(num_classes)
    if architecture == 'mobilenet_v1_gray_mstar':
        return mobilenet_v1(num_classes)
    if architecture == 'mobilenet_v3_large_gray_mstar':
        backbone = mobilenet_v3_large(weights=None, num_classes=num_classes)
        original = backbone.features[0][0]
        backbone.features[0][0] = nn.Conv2d(1, original.out_channels, kernel_size=original.kernel_size,
                                          stride=original.stride, padding=original.padding, bias=False)
        nn.init.kaiming_normal_(backbone.features[0][0].weight, mode='fan_out')
        return backbone
    if architecture == 'torchvision_vgg19_gray_mstar':
        return Vgg19Mstar(num_classes)
    if architecture == 'torchvision_swin_t_gray_mstar':
        backbone = swin_t(weights=None, num_classes=num_classes)
        patch_projection = backbone.features[0][0]
        backbone.features[0][0] = nn.Conv2d(1, patch_projection.out_channels,
                                           kernel_size=patch_projection.kernel_size,
                                           stride=patch_projection.stride)
        return backbone
    if architecture == 'vit_tiny_patch16_gray_mstar':
        import timm

        return timm.create_model('vit_tiny_patch16_224', pretrained=False, in_chans=1,
                                 num_classes=num_classes, img_size=image_size)
    raise ValueError(f'Unsupported MSTAR classifier architecture: {architecture}')


class MstarClassifier(nn.Module):
    def __init__(self, payload):
        super().__init__()
        self.classes = list(payload['class_names'])
        self.architecture = payload.get('architecture', 'torchvision_resnet18_gray_mstar')
        self.backbone = build_mstar_classifier(self.architecture, len(self.classes), payload.get('image_size', 128))
        self.backbone.load_state_dict(payload['state_dict'], strict=True)
        self.register_buffer('input_mean', torch.tensor(float(payload['normalization_mean'])).reshape(1, 1, 1, 1))
        self.register_buffer('input_std', torch.tensor(float(payload['normalization_std'])).reshape(1, 1, 1, 1))

    def normalize(self, images):
        return (images - self.input_mean.to(images)) / self.input_std.to(images)

    def forward(self, images):
        return self.backbone(self.normalize(images))


class MstarResNet18(MstarClassifier):
    def __init__(self, payload):
        if payload.get('architecture', 'torchvision_resnet18_gray_mstar') != 'torchvision_resnet18_gray_mstar':
            raise ValueError('Expected an MSTAR ResNet18 checkpoint')
        super().__init__(payload)

    def forward_with_stages(self, images):
        net = self.backbone
        h = net.maxpool(net.relu(net.bn1(net.conv1(self.normalize(images)))))
        maps = []
        for stage in (net.layer1, net.layer2, net.layer3, net.layer4):
            h = stage(h)
            maps.append(h)
        return net.fc(net.avgpool(h).flatten(1)), maps

    def forward(self, images):
        return self.forward_with_stages(images)[0]
