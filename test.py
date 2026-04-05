import torch
from PIL import Image
import torchvision.transforms as transforms
import torchvision.utils as vutils
import os
import random
from train import Generator

device = "cuda" if torch.cuda.is_available() else "cpu"

G = Generator().to(device)
G.load_state_dict(torch.load("generator.pth", map_location=device))
G.eval()

# Random image from train folder
img_name = random.choice(os.listdir("train"))
img_path = os.path.join("train", img_name)

img = Image.open(img_path).convert("RGB")

# Transform (WITH normalization)
transform = transforms.Compose([
    transforms.Resize((256, 512)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

img = transform(img)


input_img = img[:, :, :256].unsqueeze(0).to(device)

with torch.no_grad():
    output = G(input_img)


input_vis = (input_img + 1) / 2
output_vis = (output + 1) / 2

combined = torch.cat([input_vis, output_vis], dim=3)

vutils.save_image(combined, "result.png")

print(f"Result saved as result.png using image: {img_name} ")