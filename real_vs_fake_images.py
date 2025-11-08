
import os 
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import joblib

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

def load_dataset(dog_folder, cat_folder):
    
    X, y = [], []
    
    print(f"Loading dog images from {dog_folder}...")
    dog_files = os.listdir(dog_folder)
    for i, f in enumerate(dog_files):
        if i % 50 == 0:
            print(f"  Processed {i}/{len(dog_files)} dog images...")
        features = extract_features(os.path.join(dog_folder, f))
        if features is not None:
            X.append(features)
            y.append(0) 
    
    print(f"Loading cat images from {cat_folder}...")
    cat_files = os.listdir(cat_folder)
    for i, f in enumerate(cat_files):
        if i % 50 == 0:
            print(f"  Processed {i}/{len(cat_files)} cat images...")
        features = extract_features(os.path.join(cat_folder, f))
        if features is not None:
            X.append(features)
            y.append(1)  # 
    
    print(f"Dataset loaded: {len(X)} images total")
    return np.array(X), np.array(y)



X, y = load_dataset("DogVsCat/DATASET/dog", "DogVsCat/DATASET/cat")

print(f"\nFeature vector shape: {X.shape}")
print(f"Number of features per image: {X.shape[1]}")


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


print("\nTraining Random Forest classifier...")
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

joblib.dump(model, "ai_vs_real_model.pkl")
joblib.dump(scaler, 'scaler.pkl')

print(
    "Model trained and saved successfully with accuracy:",
    accuracy_score(y_test, model.predict(X_test))
)




