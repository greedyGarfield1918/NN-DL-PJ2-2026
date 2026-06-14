"""CustomCNN — Task 1 architecture designed from scratch for CIFAR-10."""
from torch import nn


class CustomCNN(nn.Module):
    """Custom CNN for CIFAR-10 — designed from scratch (NOT based on VGG).

    Design rationale:
    - 4 blocks with [c, 2c, 4c, 8c] channel doubling (starting at 32)
    - Each block: 2×Conv3→BN→ReLU, then 2×2 MaxPool
    - Global Average Pooling → compact 2-layer FC (saves params)
    - Kaiming init for ReLU, Xavier for Linear
    """
    def __init__(self, base_ch=32, num_classes=10,
                 activation='relu', use_bn=True, use_residual=False,
                 dropout=0.0):
        super().__init__()
        self.use_residual = use_residual
        act = {'relu': nn.ReLU, 'leaky_relu': nn.LeakyReLU, 'gelu': nn.GELU}[activation]
        chs = [base_ch, base_ch*2, base_ch*4, base_ch*8]

        def _conv(ic, oc):
            return nn.Conv2d(ic, oc, 3, padding=1, bias=not use_bn)

        def _block(ic, oc):
            return nn.Sequential(
                _conv(ic, oc), nn.BatchNorm2d(oc) if use_bn else nn.Identity(), act(inplace=True) if activation == 'relu' else act(),
                _conv(oc, oc), nn.BatchNorm2d(oc) if use_bn else nn.Identity(), act(inplace=True) if activation == 'relu' else act(),
            )

        self.block1 = _block(3, chs[0]);     self.pool = nn.MaxPool2d(2)
        self.block2 = _block(chs[0], chs[1])
        self.block3 = _block(chs[1], chs[2])
        self.block4 = _block(chs[2], chs[3])
        self.gap = nn.AdaptiveAvgPool2d(1)

        fc = []
        if dropout > 0: fc.append(nn.Dropout(dropout))
        fc += [nn.Linear(chs[3], 128), act(inplace=True) if activation == 'relu' else act()]
        if dropout > 0: fc.append(nn.Dropout(dropout))
        fc.append(nn.Linear(128, num_classes))
        self.classifier = nn.Sequential(*fc)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.pool(self.block1(x))
        x = self.pool(self.block2(x))
        x = self.pool(self.block3(x))
        x = self.block4(x)
        return self.classifier(self.gap(x).view(x.size(0), -1))
