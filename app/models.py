import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_FRAMES = 32
IMAGE_SIZE = 112

def preprocess_video(path, num_frames=NUM_FRAMES, image_size=IMAGE_SIZE):
    """Same preprocessing as training: uniform 32-frame sampling, grayscale,
    resize 112x112, scale to [0,1], then normalize to [-1,1].
    Returns [1, 1, T, H, W].
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open this video.")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError("Video has no readable frames.")

    indices = np.linspace(0, total - 1, num_frames).round().astype(int)
    frames = []
    current_pos = -1
    for idx in indices:
        if idx != current_pos + 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        current_pos = idx
        if not ok:
            if frames:
                frames.append(frames[-1].copy())
                continue
            cap.release()
            raise RuntimeError(f"Failed to read sampled frame {idx}.")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (image_size, image_size), interpolation=cv2.INTER_AREA)
        frames.append(gray)
    cap.release()

    arr = np.stack(frames).astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    return tensor

class Conv3DBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.skip = nn.Identity()
        if in_ch != out_ch or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_ch)
            )

    def forward(self, x):
        identity = self.skip(x)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.bn2(self.conv2(x))
        return F.relu(x + identity, inplace=True)

class CNN3DRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=3, stride=(1,2,2), padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=(1,2,2), padding=1)
        )
        self.layer1 = nn.Sequential(Conv3DBlock(32, 32), Conv3DBlock(32, 32))
        self.layer2 = nn.Sequential(
            Conv3DBlock(32, 64, stride=(2,2,2)), Conv3DBlock(64, 64)
        )
        self.layer3 = nn.Sequential(
            Conv3DBlock(64, 128, stride=(2,2,2)), Conv3DBlock(128, 128)
        )
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(128, 64), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(64, 1)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.head(self.pool(x)).squeeze(1)

# Optional BiMamba architecture. It is exposed in the UI only when
# mamba_ssm imports successfully in the current environment.
try:
    from mamba_ssm import Mamba

    class FrameEncoder(nn.Module):
        def __init__(self, feature_dim=256):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(1, 32, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(128), nn.ReLU(inplace=True),
                nn.Conv2d(128, feature_dim, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(feature_dim), nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1), nn.Flatten()
            )

        def forward(self, x):
            b, c, t, h, w = x.shape
            x = x.permute(0, 2, 1, 3, 4).contiguous().view(b*t, c, h, w)
            x = self.net(x)
            return x.view(b, t, -1)

    class BiMambaBlock(nn.Module):
        def __init__(self, d_model=256, d_state=16, d_conv=4, expand=2, dropout=0.1):
            super().__init__()
            self.norm = nn.LayerNorm(d_model)
            self.forward_mamba = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
            self.backward_mamba = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
            self.proj = nn.Linear(2*d_model, d_model)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x):
            z = self.norm(x)
            f = self.forward_mamba(z)
            b = torch.flip(self.backward_mamba(torch.flip(z, dims=[1])), dims=[1])
            return x + self.dropout(self.proj(torch.cat([f, b], dim=-1)))

    class MambaEFRegressor(nn.Module):
        def __init__(self, use_aux=True):
            super().__init__()
            self.encoder = FrameEncoder(256)
            self.temporal = nn.Sequential(BiMambaBlock(256), BiMambaBlock(256), BiMambaBlock(256))
            self.attention = nn.Sequential(nn.LayerNorm(256), nn.Linear(256,128), nn.Tanh(), nn.Linear(128,1))
            self.shared = nn.Sequential(nn.LayerNorm(256), nn.Linear(256,128), nn.GELU(), nn.Dropout(0.25))
            self.ef_head = nn.Linear(128,1)
            self.edv_head = nn.Linear(128,1)
            self.esv_head = nn.Linear(128,1)

        def forward(self, x):
            f = self.temporal(self.encoder(x))
            w = torch.softmax(self.attention(f), dim=1)
            shared = self.shared(torch.sum(w*f, dim=1))
            return {"ef": self.ef_head(shared).squeeze(1),
                    "edv": self.edv_head(shared).squeeze(1),
                    "esv": self.esv_head(shared).squeeze(1)}

except Exception:
    MambaEFRegressor = None
