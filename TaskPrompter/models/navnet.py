"""A small NavNet-style model using public torchvision components.

The model deliberately keeps the TaskPrompter training contract:

* ``semseg`` is a dense ``[B, 19, H, W]`` logit tensor;
* ``depth`` is a dense ``[B, 1, H, W]`` disparity prediction;
* ``3ddet`` is the native output of ``FCOS3DHead``.

The backbone is a standard ImageNet-pretrained torchvision ResNet-50.  It is
not the TaskPrompter backbone.  A torchvision FPN produces the feature maps;
the semantic and disparity feature maps are projected back into the detection
features with a deliberately simple additive fusion before the framework's
FCOS3D head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.ops import FeaturePyramidNetwork

from detection_toolbox.det_head import FCOS3DHead
# Importing the repository FPN triggers its MMCV registry decorator.  The
# original get_head() path performs the same side-effect import before it
# constructs FCOS3DHead; NavNet builds the head directly, so it must do so too.
from detection_toolbox.fpn import FPN as _RegisteredFCOS3DFPN  # noqa: F401
from models.transformers.taskprompter import DEConvHead


def _plain_dict(value):
    """Convert EasyDict/dict configuration values to ordinary dictionaries."""
    if isinstance(value, dict):
        return {key: _plain_dict(item) for key, item in value.items()}
    return value


def _build_resnet50(pretrained):
    """Build a torchvision ResNet-50 across old and new torchvision APIs."""
    if not pretrained:
        try:
            return resnet50(weights=None)
        except TypeError:  # torchvision <= 0.11
            return resnet50(pretrained=False)

    try:
        from torchvision.models import ResNet50_Weights

        return resnet50(weights=ResNet50_Weights.DEFAULT)
    except (ImportError, AttributeError, TypeError):  # torchvision <= 0.11
        return resnet50(pretrained=True)


class PublicResNetFPN(nn.Module):
    """Public ResNet-50 plus torchvision FPN.

    The returned feature levels are ``c2`` through ``c5`` with nominal
    strides 4, 8, 16 and 32.  The NavNet detection branch consumes c3-c5 and
    repeats c5 as the fourth input level, matching the four-input contract of
    the existing Cityscapes3D FCOS3D configuration (8, 16, 32, 32).
    """

    def __init__(self, pretrained=True, fpn_channels=256):
        super().__init__()
        backbone = _build_resnet50(pretrained)
        self.body = IntermediateLayerGetter(
            backbone,
            return_layers={
                'layer1': 'c2',
                'layer2': 'c3',
                'layer3': 'c4',
                'layer4': 'c5',
            },
        )
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=[256, 512, 1024, 2048],
            out_channels=fpn_channels,
        )

    def forward(self, image):
        return self.fpn(self.body(image))


class _TaskFeatureAdapter(nn.Sequential):
    """Small task-specific feature adapter used before the dense heads."""

    def __init__(self, channels):
        super().__init__(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )


class NavNet(nn.Module):
    """Simple public-backbone model with semantic/depth-guided FCOS3D."""

    def __init__(self, p):
        super().__init__()
        if tuple(p.TASKS.NAMES) != ('semseg', 'depth', '3ddet'):
            raise ValueError(
                'NavNet currently expects tasks '
                "['semseg', 'depth', '3ddet']"
            )

        self.target_size = tuple(int(value) for value in p.dd_label_map_size)
        self.img_ds_ratio = float(p.get('img_ds_ratio', 1.0))
        fpn_channels = int(p.get('navnet_fpn_channels', 256))
        pretrained = bool(p.get('navnet_pretrained', True))

        self.backbone = PublicResNetFPN(
            pretrained=pretrained,
            fpn_channels=fpn_channels,
        )

        self.semantic_feature = _TaskFeatureAdapter(fpn_channels)
        self.depth_feature = _TaskFeatureAdapter(fpn_channels)

        # These are the framework's dense prediction heads.  The feature at
        # c2 has nominal stride 4; DEConvHead upsamples it once and the final
        # interpolation below enforces dd_label_map_size exactly.
        self.semseg_head = DEConvHead(fpn_channels, 19)
        self.depth_head = DEConvHead(fpn_channels, 1)

        # Minimal additive cross-task guidance.  Keeping these projections
        # separate lets the detection loss send gradients to both task paths.
        self.semantic_to_detection = nn.Conv2d(
            fpn_channels, fpn_channels, kernel_size=1
        )
        self.depth_to_detection = nn.Conv2d(
            fpn_channels, fpn_channels, kernel_size=1
        )

        det_cfg = _plain_dict(p.det_head_params)
        det_cfg['neck_cfg']['in_channels'] = [fpn_channels] * 4
        self.det_head = FCOS3DHead(**det_cfg)
        self.det_head.init_weights()

    def forward(self, image):
        # TaskPrompter's Cityscapes3D config uses img_ds_ratio before its
        # backbone.  Keeping the same preprocessing preserves the detector's
        # configured point strides while using a public ResNet backbone.
        if self.img_ds_ratio != 1.0:
            image = F.interpolate(
                image,
                scale_factor=self.img_ds_ratio,
                mode='bilinear',
                align_corners=False,
            )

        pyramid = self.backbone(image)
        c2 = pyramid['c2']
        c3 = pyramid['c3']
        c4 = pyramid['c4']
        c5 = pyramid['c5']

        semantic_feature = self.semantic_feature(c2)
        depth_feature = self.depth_feature(c2)

        semseg = self.semseg_head(semantic_feature)
        depth = self.depth_head(depth_feature)
        semseg = F.interpolate(
            semseg, size=self.target_size, mode='bilinear', align_corners=False
        )
        depth = F.interpolate(
            depth, size=self.target_size, mode='bilinear', align_corners=False
        )

        semantic_guide = self.semantic_to_detection(semantic_feature)
        depth_guide = self.depth_to_detection(depth_feature)
        guidance = semantic_guide + depth_guide

        # FCOS3DHead's internal FPN expects four input levels.  c3/c4/c5/c5
        # has the same nominal stride pattern as the framework's Cityscapes3D
        # configuration: 8, 16, 32, 32.
        det_features = []
        for feature in (c3, c4, c5, c5):
            guide = F.interpolate(
                guidance,
                size=feature.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )
            det_features.append(feature + guide)

        # The FCOS3D neck is implemented in this repository and accepts the
        # same tuple/list interchangeably as the original TaskPrompter path.
        det = self.det_head(det_features)
        return {
            'semseg': semseg,
            'depth': depth,
            '3ddet': det,
        }
