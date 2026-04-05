import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os


class Pix2PixDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.images = os.listdir(root_dir)
        self.transform = transforms.Compose([
            transforms.Resize((256, 512)),
            transforms.ToTensor(),
transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.images[idx])
        image = Image.open(img_path).convert("RGB")

        image = self.transform(image)

        input_img = image[:, :, :256]   # left half
        target_img = image[:, :, 256:]  # right half

        return input_img, target_img


class Generator(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1),   # 256 → 128
            nn.ReLU(),

            nn.ConvTranspose2d(64, 3, 4, 2, 1),  # 128 → 256
            nn.Tanh()
        )

    def forward(self, x):
        return self.model(x)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(6, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 1, 4, 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x, y):
        return self.model(torch.cat([x, y], dim=1))


device = "cuda" if torch.cuda.is_available() else "cpu"

dataset = Pix2PixDataset("train/")
loader = DataLoader(dataset, batch_size=4, shuffle=True)

G = Generator().to(device)
D = Discriminator().to(device)

opt_G = torch.optim.Adam(G.parameters(), lr=0.0002)
opt_D = torch.optim.Adam(D.parameters(), lr=0.0002)

loss_fn = nn.BCELoss()
L1 = nn.L1Loss()

for epoch in range(30):
    for x, y in loader:
        x, y = x.to(device), y.to(device)

        # Train Discriminator
        fake = G(x)

        D_real = D(x, y)
        D_fake = D(x, fake.detach())

        loss_D = loss_fn(D_real, torch.ones_like(D_real)) + \
                 loss_fn(D_fake, torch.zeros_like(D_fake))

        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        # Train Generator
        D_fake = D(x, fake)

        loss_G = loss_fn(D_fake, torch.ones_like(D_fake)) + L1(fake, y)

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

    print(f"Epoch {epoch+1} completed")

# Save model
torch.save(G.state_dict(), "generator.pth")
print("Training Finished ✅")