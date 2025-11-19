import torch
import torch.nn as nn
import torch.nn.functional as F

# --- 여기 두 줄은 네가 올린 resnet_fpn.py 기준 경로에 맞춰 수정 ---
from fpn.model.faster_rcnn.resnet_fpn import resnet50, resnet101   # 이미지넷 pretrained ResNet

class ResNetFPNBackbone(nn.Module):
    """
    Faster-RCNN에서 쓰던 ResNet + FPN 중
    'feature extractor' 부분만 따로 뽑은 backbone.

    forward(x) -> dict {
        'c2','c3','c4','c5': ResNet stage feature,
        'p2','p3','p4','p5': FPN pyramid feature (채널수 256)
    }
    """

    def __init__(self, depth=50, pretrained=True):
        super().__init__()

        # ----- 1) ResNet backbone 불러오기 -----
        if depth == 50:
            base = resnet50(pretrained=pretrained)
            in_channels_list = [256, 512, 1024, 2048]
        elif depth == 101:
            base = resnet101(pretrained=pretrained)
            in_channels_list = [256, 512, 1024, 2048]
        else:
            raise NotImplementedError("Only res50 / res101 supported")

        # C1~C5 중 C2~C5만 사용
        self.layer0 = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)  # C1
        self.layer1 = base.layer1   # C2 (256)
        self.layer2 = base.layer2   # C3 (512)
        self.layer3 = base.layer3   # C4 (1024)
        self.layer4 = base.layer4   # C5 (2048)

        # ----- 2) FPN layers (Faster-RCNN 코드에서 따온 부분) -----
        # Top layer: C5 -> P5
        self.toplayer = nn.Conv2d(in_channels_list[3], 256, kernel_size=1, stride=1, padding=0)

        # Lateral layers: C4,C3,C2 -> 256
        self.latlayer1 = nn.Conv2d(in_channels_list[2], 256, kernel_size=1, stride=1, padding=0)
        self.latlayer2 = nn.Conv2d(in_channels_list[1], 256, kernel_size=1, stride=1, padding=0)
        self.latlayer3 = nn.Conv2d(in_channels_list[0], 256, kernel_size=1, stride=1, padding=0)

        # Smooth layers
        self.smooth1 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.smooth2 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.smooth3 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)

    def _upsample_add(self, x, y):
        """FPN에서 쓰는 upsample+add 연산"""
        _, _, H, W = y.size()
        return F.interpolate(x, size=(H, W), mode='nearest') + y

    def forward(self, x):
        # ----- ResNet backbone -----
        c1 = self.layer0(x)   # /4
        c2 = self.layer1(c1)  # /4   (256)
        c3 = self.layer2(c2)  # /8   (512)
        c4 = self.layer3(c3)  # /16  (1024)
        c5 = self.layer4(c4)  # /32  (2048)

        # ----- FPN top-down -----
        p5 = self.toplayer(c5)                             # /32
        p4 = self._upsample_add(p5, self.latlayer1(c4))    # /16
        p3 = self._upsample_add(p4, self.latlayer2(c3))    # /8
        p2 = self._upsample_add(p3, self.latlayer3(c2))    # /4

        # Smooth
        p4 = self.smooth1(p4)
        p3 = self.smooth2(p3)
        p2 = self.smooth3(p2)

        return {
            "c2": c2, "c3": c3, "c4": c4, "c5": c5,
            "p2": p2, "p3": p3, "p4": p4, "p5": p5,
        }

    @property
    def out_channels(self):
        # FPN 피처 채널 수
        return 256
