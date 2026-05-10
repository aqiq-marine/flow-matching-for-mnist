# 激重

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# ============================================================
# Config
# ============================================================

device = "cuda" if torch.cuda.is_available() else "cpu"

batch_size = 128
epochs = 10
lr = 1e-4

image_size = 28
num_classes = 10

# ============================================================
# Dataset
# ============================================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=True,
    drop_last=True
)

# ============================================================
# Sinusoidal Time Embedding
# ============================================================

class TimeEmbedding(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):

        half_dim = self.dim // 2

        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(
            torch.arange(half_dim, device=t.device) * -emb
        )

        emb = t[:, None] * emb[None, :]

        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)

        return emb

# ============================================================
# Residual Block
# ============================================================

class ResBlock(nn.Module):

    def __init__(self, in_ch, out_ch, emb_dim):

        super().__init__()

        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

        self.emb_layer = nn.Linear(emb_dim, out_ch)

        self.norm1 = nn.GroupNorm(8, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)

        self.act = nn.SiLU()

        if in_ch != out_ch:
            self.shortcut = nn.Conv2d(in_ch, out_ch, 1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x, emb):

        h = self.conv1(x)
        h = self.norm1(h)

        emb_out = self.emb_layer(emb)
        emb_out = emb_out[:, :, None, None]

        h = h + emb_out

        h = self.act(h)

        h = self.conv2(h)
        h = self.norm2(h)
        h = self.act(h)

        return h + self.shortcut(x)

# ============================================================
# UNet
# ============================================================

class ConditionalUNet(nn.Module):

    def __init__(self):

        super().__init__()

        time_dim = 128
        label_dim = 128
        emb_dim = time_dim + label_dim

        self.time_embedding = TimeEmbedding(time_dim)

        self.label_embedding = nn.Embedding(
            num_classes,
            label_dim
        )

        # Encoder
        self.enc1 = ResBlock(1, 64, emb_dim)
        self.down1 = nn.Conv2d(64, 64, 4, stride=2, padding=1)

        self.enc2 = ResBlock(64, 128, emb_dim)
        self.down2 = nn.Conv2d(128, 128, 4, stride=2, padding=1)

        # Bottleneck
        self.bot1 = ResBlock(128, 256, emb_dim)
        self.bot2 = ResBlock(256, 256, emb_dim)

        # Decoder
        self.up1 = nn.ConvTranspose2d(
            256,
            128,
            4,
            stride=2,
            padding=1
        )

        self.dec1 = ResBlock(256, 128, emb_dim)

        self.up2 = nn.ConvTranspose2d(
            128,
            64,
            4,
            stride=2,
            padding=1
        )

        self.dec2 = ResBlock(128, 64, emb_dim)

        self.final = nn.Conv2d(64, 1, 1)

    def forward(self, x, t, y):

        t_emb = self.time_embedding(t)
        y_emb = self.label_embedding(y)

        emb = torch.cat([t_emb, y_emb], dim=1)

        # Encoder
        e1 = self.enc1(x, emb)
        d1 = self.down1(e1)

        e2 = self.enc2(d1, emb)
        d2 = self.down2(e2)

        # Bottleneck
        b = self.bot1(d2, emb)
        b = self.bot2(b, emb)

        # Decoder
        u1 = self.up1(b)

        # サイズ調整
        if u1.shape[-1] != e2.shape[-1]:
            u1 = F.interpolate(
                u1,
                size=e2.shape[-2:]
            )

        u1 = torch.cat([u1, e2], dim=1)
        u1 = self.dec1(u1, emb)

        u2 = self.up2(u1)

        if u2.shape[-1] != e1.shape[-1]:
            u2 = F.interpolate(
                u2,
                size=e1.shape[-2:]
            )

        u2 = torch.cat([u2, e1], dim=1)
        u2 = self.dec2(u2, emb)

        return self.final(u2)

# ============================================================
# Model
# ============================================================

model = ConditionalUNet().to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=lr
)

# ============================================================
# Conditional Flow Matching Training
# ============================================================

for epoch in range(epochs):

    model.train()

    total_loss = 0

    for x1, y in loader:

        x1 = x1.to(device)
        y = y.to(device)

        B = x1.shape[0]

        # source noise
        x0 = torch.randn_like(x1)

        # sample t
        t = torch.rand(B, device=device)

        t_view = t[:, None, None, None]

        # interpolation path
        xt = (1 - t_view) * x0 + t_view * x1

        # target velocity
        target_v = x1 - x0

        # predict velocity
        pred_v = model(xt, t, y)

        loss = F.mse_loss(pred_v, target_v)

        optimizer.zero_grad()
        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)

    print(f"Epoch {epoch+1} | Loss: {avg_loss:.4f}")

# ============================================================
# Sampling
# ============================================================

@torch.no_grad()
def sample(model, label=0, steps=100):

    model.eval()

    x = torch.randn(1, 1, 28, 28).to(device)

    y = torch.tensor([label], device=device)

    dt = 1.0 / steps

    for i in range(steps):

        t = torch.tensor(
            [i / steps],
            device=device
        )

        v = model(x, t, y)

        x = x + v * dt

    return x

# ============================================================
# Generate
# ============================================================

fig, axes = plt.subplots(1, 10, figsize=(15, 2))

for digit in range(10):

    img = sample(model, label=digit)

    img = img[0, 0].cpu()

    img = (img.clamp(-1, 1) + 1) / 2

    axes[digit].imshow(img, cmap="gray")

    axes[digit].axis("off")
    axes[digit].set_title(str(digit))

plt.tight_layout()
plt.show()
