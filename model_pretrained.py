import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    VGG16_Weights,
    VGG19_Weights,
    ResNet18_Weights,
    ResNet34_Weights,
    MobileNet_V2_Weights,
)


_WEIGHTS = {
    "vgg16": VGG16_Weights.DEFAULT,
    "vgg19": VGG19_Weights.DEFAULT,
    "resnet18": ResNet18_Weights.DEFAULT,
    "resnet34": ResNet34_Weights.DEFAULT,
    "mobilenet_v2": MobileNet_V2_Weights.DEFAULT,
}


def _adapt_first_conv(conv, in_chans):
    if in_chans == 3:
        return conv

    new_conv = nn.Conv2d(
        in_chans,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=(conv.bias is not None),
        padding_mode=conv.padding_mode,
    )
    with torch.no_grad():
        if conv.weight.shape[1] == 3:
            # Average RGB weights for grayscale input
            new_conv.weight.copy_(conv.weight.mean(dim=1, keepdim=True))
        else:
            new_conv.weight.copy_(conv.weight)
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    return new_conv


def _vgg_backbone(name, pretrained, in_chans, keep_width):
    if name == "vgg16":
        model = models.vgg16(weights=_WEIGHTS["vgg16"] if pretrained else None)
    else:
        model = models.vgg19(weights=_WEIGHTS["vgg19"] if pretrained else None)

    if in_chans != 3:
        model.features[0] = _adapt_first_conv(model.features[0], in_chans)

    if keep_width:
        pool_indices = [i for i, m in enumerate(model.features) if isinstance(m, nn.MaxPool2d)]
        for idx in pool_indices[-2:]:
            model.features[idx].kernel_size = (2, 1)
            model.features[idx].stride = (2, 1)

    return model.features


def _resnet_backbone(name, pretrained, in_chans, keep_width):
    if name == "resnet18":
        model = models.resnet18(weights=_WEIGHTS["resnet18"] if pretrained else None)
    else:
        model = models.resnet34(weights=_WEIGHTS["resnet34"] if pretrained else None)

    if in_chans != 3:
        model.conv1 = _adapt_first_conv(model.conv1, in_chans)

    if keep_width:
        # Reduce downsampling in width for layer3 and layer4
        for layer in [model.layer3, model.layer4]:
            block0 = layer[0]
            if hasattr(block0, "conv1") and block0.conv1.stride == (2, 2):
                block0.conv1.stride = (2, 1)
                if block0.downsample is not None:
                    block0.downsample[0].stride = (2, 1)

    backbone = nn.Sequential(*list(model.children())[:-2])
    return backbone


def _mobilenet_v2_backbone(pretrained, in_chans):
    model = models.mobilenet_v2(
        weights=_WEIGHTS["mobilenet_v2"] if pretrained else None
    )
    if in_chans != 3:
        model.features[0][0] = _adapt_first_conv(model.features[0][0], in_chans)
    return model.features


def _infer_feature_dim(backbone, img_h, img_w, in_chans):
    with torch.no_grad():
        x = torch.zeros(1, in_chans, img_h, img_w)
        y = backbone(x)
        return y.size(1)


class PretrainedCTC(nn.Module):
    def __init__(
        self,
        num_classes,
        backbone_name="vgg16",
        pretrained=True,
        freeze_backbone=False,
        img_h=32,
        img_w=128,
        in_chans=1,
        keep_width=True,
    ):
        super().__init__()

        name = backbone_name.lower()
        if name in ["vgg16", "vgg19"]:
            self.backbone = _vgg_backbone(name, pretrained, in_chans, keep_width)
        elif name in ["resnet18", "resnet34"]:
            self.backbone = _resnet_backbone(name, pretrained, in_chans, keep_width)
        elif name == "mobilenet_v2":
            self.backbone = _mobilenet_v2_backbone(pretrained, in_chans)
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        feature_dim = _infer_feature_dim(self.backbone, img_h, img_w, in_chans)
        self.fc = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        x = self.backbone(x)  # (B, C, H, W)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, x.size(3)))
        x = x.squeeze(2)      # (B, C, W)
        x = x.permute(0, 2, 1)  # (B, W, C)
        x = self.fc(x)        # (B, W, num_classes)
        return x
