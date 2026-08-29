"""A small NavNet-style model using public pretrained backbones.

The model deliberately keeps the TaskPrompter training contract:

* ``semseg`` is a dense ``[B, 19, H, W]`` logit tensor;
* ``depth`` is a dense ``[B, 1, H, W]`` disparity prediction;
* ``3ddet`` is the native output of ``FCOS3DHead``.

The backbone can be a standard torchvision ResNet-50 or a standard timm Swin
Transformer.  Neither path uses the TaskPrompter backbone.  A torchvision FPN
normalizes their multi-scale outputs; semantic and disparity features are then
projected back into the detection features with a deliberately simple additive
fusion before the framework's FCOS3D head.
"""

from collections import OrderedDict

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


class PublicSwinFPN(nn.Module):
    """Standard timm Swin backbone plus torchvision FPN.

    The recommended TaskPrompter environment uses timm==0.5.4, whose Swin
    implementation does not support ``features_only=True``.  We therefore
    create the ordinary classification model and capture the output of the
    last block in each stage.  These are the four pre-downsampling features at
    strides 4/8/16/32.  This is the public classification backbone from timm,
    not the prompt-augmented Swin implementation shipped with TaskPrompter.

    Different timm releases use NCHW or NHWC internally for Swin.  The
    conversion helper supports both layouts.
    """

    def __init__(
        self,
        model_name,
        pretrained=True,
        fpn_channels=256,
        img_size=(768, 1536),
    ):
        super().__init__()
        import timm

        self.model_name = model_name
        # timm 0.5.4 loads every checkpoint buffer strictly, including
        # resolution-dependent attention masks.  Build the requested
        # Cityscapes resolution first, then load only reusable parameters.
        self.body = timm.create_model(
            model_name,
            pretrained=False,
            img_size=img_size,
        )
        if pretrained:
            self._load_pretrained_weights()

        # NavNet consumes spatial stage features, not ImageNet class logits.
        # Remove the public classifier after loading its checkpoint so DDP
        # does not see trainable parameters that can never contribute to loss.
        if hasattr(self.body, 'reset_classifier'):
            self.body.reset_classifier(0)
        else:
            self.body.head = nn.Identity()

        # Move the final Swin norm onto the C5 feature path.  Leaving it at
        # the classification tail would compute an output that NavNet drops.
        self.output_norm = getattr(self.body, 'norm', nn.Identity())
        self.body.norm = nn.Identity()
        self.in_channels = self._get_stage_channels(self.body)
        patch_grid = getattr(self.body.patch_embed, 'grid_size', None)
        if patch_grid is None:
            patch_size = self.body.patch_embed.patch_size
            if not isinstance(patch_size, (tuple, list)):
                patch_size = (patch_size, patch_size)
            patch_grid = (
                int(img_size[0] // patch_size[0]),
                int(img_size[1] // patch_size[1]),
            )
        self.patch_grid = tuple(int(value) for value in patch_grid)
        self._stage_outputs = {}
        self._stage_hooks = []
        for index, stage in enumerate(self.body.layers):
            if not hasattr(stage, 'blocks') or len(stage.blocks) == 0:
                raise ValueError(
                    '{} stage {} has no transformer blocks'.format(
                        model_name, index
                    )
                )
            self._stage_hooks.append(
                stage.blocks[-1].register_forward_hook(
                    self._make_stage_hook(index)
                )
            )

        self.fpn = FeaturePyramidNetwork(
            in_channels_list=self.in_channels,
            out_channels=fpn_channels,
        )

    def _load_pretrained_weights(self):
        """Load public timm weights while dropping dynamic Swin buffers."""
        import torch.hub

        default_cfg = getattr(self.body, 'default_cfg', {}) or {}
        checkpoint_url = default_cfg.get('url', '')
        if not checkpoint_url:
            public_urls = {
                'swin_base_patch4_window12_384':
                    'https://github.com/SwinTransformer/storage/releases/'
                    'download/v1.0.0/swin_base_patch4_window12_384_22kto1k.pth',
            }
            checkpoint_url = public_urls.get(self.model_name, '')
        if not checkpoint_url:
            raise RuntimeError(
                'No pretrained URL is registered for the requested Swin model'
            )

        checkpoint = torch.hub.load_state_dict_from_url(
            checkpoint_url,
            map_location='cpu',
            check_hash=False,
        )
        if isinstance(checkpoint, dict):
            if 'state_dict' in checkpoint:
                checkpoint = checkpoint['state_dict']
            elif 'model' in checkpoint:
                checkpoint = checkpoint['model']

        model_state = self.body.state_dict()
        reusable_state = {}
        for key, value in checkpoint.items():
            for prefix in ('module.', 'model.'):
                if key.startswith(prefix):
                    key = key[len(prefix):]
                    break
            if 'attn_mask' in key:
                continue
            if key in model_state and tuple(model_state[key].shape) != tuple(value.shape):
                raise RuntimeError(
                    'Pretrained Swin parameter shape mismatch for {}: '
                    'checkpoint {}, model {}'.format(
                        key, tuple(value.shape), tuple(model_state[key].shape)
                    )
                )
            reusable_state[key] = value

        self.body.load_state_dict(reusable_state, strict=False)

    @staticmethod
    def _get_stage_channels(body):
        """Read stage widths across old and new timm Swin implementations."""
        feature_info = getattr(body, 'feature_info', None)
        if feature_info is not None:
            if hasattr(feature_info, 'channels'):
                channels = list(feature_info.channels())
            else:
                channels = [item['num_chs'] for item in feature_info]
            if len(channels) == 4:
                return channels

        embed_dim = int(body.embed_dim)
        return [embed_dim * (2 ** index) for index in range(4)]

    def _make_stage_hook(self, index):
        def save_output(_module, _inputs, output):
            # Some custom/newer timm blocks return auxiliary values.  Standard
            # timm==0.5.4 returns the feature tensor directly.
            if isinstance(output, (tuple, list)):
                output = output[0]
            self._stage_outputs[index] = output

        return save_output

    @staticmethod
    def _to_nchw(feature, channels, stage_index, patch_grid):
        if feature.ndim == 3:
            # timm==0.5.4's Swin blocks expose B, H*W, C tensors.
            height = patch_grid[0] // (2 ** stage_index)
            width = patch_grid[1] // (2 ** stage_index)
            if feature.shape[1] != height * width:
                raise ValueError(
                    'Cannot reshape Swin stage {} with shape {} to {}x{}'.format(
                        stage_index, tuple(feature.shape), height, width
                    )
                )
            return feature.transpose(1, 2).reshape(
                feature.shape[0], channels, height, width
            )
        if feature.ndim != 4:
            raise ValueError(
                'Swin feature must be four-dimensional, got {}'.format(
                    tuple(feature.shape)
                )
            )
        if feature.shape[1] == channels:
            return feature
        if feature.shape[-1] == channels:
            return feature.permute(0, 3, 1, 2).contiguous()
        raise ValueError(
            'Cannot locate the {}-channel dimension in Swin feature {}'.format(
                channels, tuple(feature.shape)
            )
        )

    def forward(self, image):
        self._stage_outputs.clear()
        if hasattr(self.body, 'forward_features'):
            _ = self.body.forward_features(image)
        else:
            _ = self.body(image)
        if len(self._stage_outputs) != len(self.in_channels):
            raise RuntimeError(
                'Swin hooks captured {} stages, expected {}'.format(
                    len(self._stage_outputs), len(self.in_channels)
                )
            )
        features = OrderedDict()
        last_stage = len(self.in_channels) - 1
        for index, channels in enumerate(self.in_channels):
            feature = self._stage_outputs[index]
            # The hook captures the last stage before the classification
            # model's final LayerNorm.  Apply that public backbone norm to C5
            # explicitly so its parameters participate in the NavNet loss.
            if index == last_stage:
                feature = self.output_norm(feature)
            features['c{}'.format(index + 2)] = self._to_nchw(
                feature,
                channels,
                index,
                self.patch_grid,
            )
        return self.fpn(features)


def _build_public_backbone(p, fpn_channels, img_size):
    """Build a public backbone selected entirely through the experiment cfg."""
    backbone_name = p.get('navnet_backbone', 'resnet50')
    pretrained = bool(p.get('navnet_pretrained', True))

    if backbone_name == 'resnet50':
        return PublicResNetFPN(
            pretrained=pretrained,
            fpn_channels=fpn_channels,
        )

    if backbone_name.startswith('swin_'):
        return PublicSwinFPN(
            model_name=backbone_name,
            pretrained=pretrained,
            fpn_channels=fpn_channels,
            img_size=img_size,
        )

    raise ValueError(
        'Unsupported NavNet backbone {!r}. Use resnet50 or a public timm '
        'Swin model name.'.format(backbone_name)
    )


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
        self.backbone_input_size = tuple(
            int(round(value * self.img_ds_ratio)) for value in p.TRAIN.SCALE
        )

        self.backbone = _build_public_backbone(
            p=p,
            fpn_channels=fpn_channels,
            img_size=self.backbone_input_size,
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
        # configured point strides while using a public backbone.
        if tuple(image.shape[-2:]) != self.backbone_input_size:
            image = F.interpolate(
                image,
                size=self.backbone_input_size,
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
