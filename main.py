import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# =========================
# Config
# =========================

device = "cuda" if torch.cuda.is_available() else "cpu"

batch_size = 256
epochs = 10
lr = 1e-3

image_dim = 28 * 28
num_classes = 10
time_embed_dim = 32
label_embed_dim = 32

# =========================
# MNIST Dataset
# =========================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
    transforms.Lambda(lambda x: x.view(-1)),
])

dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# =========================
# Time Embedding
# =========================

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        """
        t: (B,)
        """
        half = self.dim // 2

        emb = torch.exp(
            torch.arange(half, device=t.device)
            * -(torch.log(torch.tensor(10000.0)) / (half - 1))
        )

        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)

        return emb

# =========================
# Conditional Flow Model
# =========================

class ConditionalFlow(nn.Module):
    def __init__(self):
        super().__init__()

        self.time_embedding = TimeEmbedding(time_embed_dim)
        self.label_embedding = nn.Embedding(num_classes, label_embed_dim)

        input_dim = image_dim + time_embed_dim + label_embed_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),

            nn.Linear(512, 512),
            nn.ReLU(),

            nn.Linear(512, 512),
            nn.ReLU(),

            nn.Linear(512, image_dim)
        )

    def forward(self, x, t, y):
        """
        x: (B, 784)
        t: (B,)
        y: (B,)
        """

        t_emb = self.time_embedding(t)
        y_emb = self.label_embedding(y)

        h = torch.cat([x, t_emb, y_emb], dim=1)

        return self.net(h)

model = ConditionalFlow().to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=lr)

# =========================
# Training (Conditional Flow Matching)
# =========================

for epoch in range(epochs):

    model.train()
    total_loss = 0

    for x1, y in loader:

        x1 = x1.to(device)
        y = y.to(device)

        B = x1.size(0)

        # noise source
        x0 = torch.randn_like(x1)

        # sample time
        t = torch.rand(B, device=device)

        t_expand = t[:, None]

        # interpolation path
        xt = (1 - t_expand) * x0 + t_expand * x1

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

# =========================
# Sampling
# =========================

@torch.no_grad()
def sample(model, style=0, num_steps=100):

    model.eval()

    # initial noise
    x = torch.randn(1, image_dim).to(device)

    y = torch.tensor([style], device=device)

    dt = 1.0 / num_steps

    for i in range(num_steps):

        t = torch.tensor([i / num_steps], device=device)

        v = model(x, t, y)

        # Euler integration
        x = x + v * dt

    img = x.view(28, 28).cpu()

    return img

# =========================
# Generate Digits
# =========================

fig, axes = plt.subplots(1, 10, figsize=(15, 2))

for digit in range(10):

    img = sample(model, style=digit)

    axes[digit].imshow(img, cmap="gray")
    axes[digit].axis("off")
    axes[digit].set_title(str(digit))

plt.tight_layout()
plt.show()
