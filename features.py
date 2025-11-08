# features.py
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# Check if GPU is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load pretrained ResNet50 model
resnet = models.resnet50(pretrained=True)
# Remove the final classification layer to get embeddings
resnet = nn.Sequential(*list(resnet.children())[:-1])
resnet = resnet.to(device)
resnet.eval()  # Set to evaluation mode

# Define image preprocessing pipeline (same as ImageNet)
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])



def extract_features(image_path):
  
    try:
        #
        img = Image.open(image_path).convert('RGB')
        
       
        img_tensor = preprocess(img).unsqueeze(0) 
        img_tensor = img_tensor.to(device)
        
        
        with torch.no_grad():
            features = resnet(img_tensor)
        
        
        features = features.squeeze().cpu().numpy()
        
        return features
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

