# gradient_attention.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleGradAttention(nn.Module):
    """
    RGB → Gray → 6 gradient kernels → (1/1, 1/2, 1/4) scale gradient energy →
    scale-wise fusion → resize to target_size → spatial softmax → A(B,1,H_t,W_t).
    
    옵션:
      - num_scales: 1, 2, 3 (ablation)
      - learnable_weights: True/False (scale fusion weight 학습 여부)
      - use_mscp: True/False (Multi-scale Conv Pyramid 사용 여부)
    """
    def __init__(self,
                 num_scales: int = 3,
                 learnable_weights: bool = False,
                 use_mscp: bool = False):
        super().__init__()
        assert num_scales in [1, 2, 3], "num_scales must be 1, 2, or 3"
        self.num_scales = num_scales
        self.learnable_weights = learnable_weights
        self.use_mscp = use_mscp

        # -------------------------
        # 6개 2D gradient kernels (전부 3x3)
        # 논문 계열: Sobel X/Y, Scharr X/Y, Laplacian, Roberts 근사 등
        # -------------------------
        sobel_x = torch.tensor(
            [[[-1., 0., 1.],
              [-2., 0., 2.],
              [-1., 0., 1.]]]
        )
        sobel_y = torch.tensor(
            [[[1., 2., 1.],
              [0., 0., 0.],
              [-1., -2., -1.]]]
        )
        # Roberts를 3x3 근사
        roberts_x = torch.tensor(
            [[[1., 0., 0.],
              [0., -1., 0.],
              [0., 0., 0.]]]
        )
        roberts_y = torch.tensor(
            [[[0., 1., 0.],
              [-1., 0., 0.],
              [0., 0., 0.]]]
        )
        laplacian = torch.tensor(
            [[[0., 1., 0.],
              [1., -4., 1.],
              [0., 1., 0.]]]
        )
        scharr_x = torch.tensor(
            [[[-3., 0., 3.],
              [-10., 0., 10.],
              [-3., 0., 3.]]]
        )

        kernels = torch.stack([
            sobel_x,
            sobel_y,
            roberts_x,
            roberts_y,
            laplacian,
            scharr_x
        ], dim=0)  # (6,1,3,3)
        self.register_buffer("grad_kernels", kernels)

        # -------------------------
        # scale fusion weight (1, 2, 3 scale용)
        # -------------------------
        if self.learnable_weights:
            # 초기값은 (0.5, 0.3, 0.2) 비슷하게
            init = torch.tensor([0.5, 0.3, 0.2])
            self.scale_weights = nn.Parameter(init)
        else:
            self.register_buffer(
                "scale_weights",
                torch.tensor([0.5, 0.3, 0.2])
            )

        # -------------------------
        # Multi-Scale Conv Pyramid (선택)
        # 각 scale의 energy map에 대해 3x3 conv 한 번 더 태우는 구조
        # -------------------------
        if self.use_mscp:
            # E1,E2,E3 각각에 대응하는 conv (channel=1→1)
            self.conv_s1 = nn.Conv2d(1, 1, kernel_size=3, padding=1)
            self.conv_s2 = nn.Conv2d(1, 1, kernel_size=3, padding=1)
            self.conv_s3 = nn.Conv2d(1, 1, kernel_size=3, padding=1)

    @staticmethod
    def rgb_to_gray(images: torch.Tensor) -> torch.Tensor:
        """
        images: (B,3,H,W)
        return: gray (B,1,H,W)
        """
        r, g, b = images[:, 0:1], images[:, 1:2], images[:, 2:3]
        gray = 0.2989 * r + 0.5870 * g + 0.1140 * b
        return gray

    def _single_scale_grad(self, gray: torch.Tensor) -> torch.Tensor:
        """
        gray: (B,1,H,W)
        return: energy (B,1,H,W)
        """
        G = F.conv2d(gray, self.grad_kernels, padding=1)  # (B,6,H,W)
        E = G.abs().mean(dim=1, keepdim=True)             # (B,1,H,W)
        return E

    def _build_multi_scale_energy(self, gray: torch.Tensor):
        """
        gray: (B,1,H,W)
        return: list of [E1, E2, E3] (각각 (B,1,H,W)에 맞춰 upsample된 상태)
        """
        B, _, H, W = gray.shape

        # scale 1: original
        E1 = self._single_scale_grad(gray)  # (B,1,H,W)

        energies = [E1]

        if self.num_scales >= 2:
            # scale 2: 1/2
            gray2 = F.interpolate(gray, scale_factor=0.5, mode='bilinear',
                                  align_corners=False)
            E2_small = self._single_scale_grad(gray2)
            E2 = F.interpolate(E2_small, size=(H, W), mode='bilinear',
                               align_corners=False)
            energies.append(E2)

        if self.num_scales >= 3:
            # scale 3: 1/4
            gray3 = F.interpolate(gray, scale_factor=0.25, mode='bilinear',
                                  align_corners=False)
            E3_small = self._single_scale_grad(gray3)
            E3 = F.interpolate(E3_small, size=(H, W), mode='bilinear',
                               align_corners=False)
            energies.append(E3)

        return energies  # 길이: num_scales

    def forward(self, images: torch.Tensor, target_size):
        """
        images: (B,3,H_in,W_in)
        target_size: (H_t, W_t) = attention map이 맞출 F_di spatial 크기
        return: A (B,1,H_t,W_t)
        """
        B, C, H_in, W_in = images.shape
        H_t, W_t = target_size

        # 1) RGB → Gray
        gray = self.rgb_to_gray(images)  # (B,1,H_in,W_in)

        # 2) multi-scale energy 생성
        energies = self._build_multi_scale_energy(gray)  # list of (B,1,H_in,W_in)

        # 3) (선택) MSCP Conv로 각 scale을 한 번 refinement
        if self.use_mscp:
            E_refined = []
            for idx, E in enumerate(energies):
                if idx == 0:
                    E_refined.append(self.conv_s1(E))
                elif idx == 1:
                    E_refined.append(self.conv_s2(E))
                elif idx == 2:
                    E_refined.append(self.conv_s3(E))
            energies = E_refined

        # 4) scale fusion
        #    사용 스케일 개수만큼 weight를 normalize해서 사용
        w = self.scale_weights
        # w: (3,)지만 num_scales에 따라 앞부분만 사용
        w = w[:self.num_scales]
        # normalization (sum=1)
        w = w / (w.sum() + 1e-6)

        # w[0] * E1 + w[1] * E2 + ...
        Att = 0.0
        for i, E in enumerate(energies):
            Att = Att + w[i] * E

        # 5) detection/depth feature resolution에 맞게 resize (예: 36x160)
        Att_small = F.interpolate(Att, size=(H_t, W_t),
                                  mode='bilinear', align_corners=False)  # (B,1,H_t,W_t)

        # # 6) spatial softmax로 normalize
        # att_flat = Att_small.view(B, -1)           # (B, H_t*W_t)
        # A_flat = F.softmax(att_flat, dim=1)
        # A = A_flat.view(B, 1, H_t, W_t)
        A = torch.sigmoid(Att_small)
        
        # # 대안: Min-Max Scaling (가장 확실한 방법)
        # # 각 배치별로 최소값 0, 최대값 1로 맞춤
        # B = Att_small.size(0)
        
        # # (B, 1, H*W) 로 펴서 min/max 계산
        # flat = Att_small.view(B, -1)
        # min_v = flat.min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        # max_v = flat.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        
        # # 분모가 0이 되는 것 방지 (+1e-6)
        # A = (Att_small - min_v) / (max_v - min_v + 1e-6)

        return A
