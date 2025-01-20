from flask import Flask, request, jsonify
from PIL import Image
import io
import torch
import torchvision.transforms as transforms

from custom_model import CustomCNN

app = Flask(__name__)

# Load the trained model
num_classes = 3
model_path = 'models/L2_best_model.pth'

model = CustomCNN([2, 2, 2, 2], num_classes)
model.load_state_dict(torch.load(model_path))

# Define the same transformation as used during training
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})

    img_bytes = file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img)
        _, predicted = torch.max(outputs, 1)

    class_names = ['apple', 'car', 'person']
    predicted_class = class_names[predicted.item()]
    return jsonify({'class': predicted_class})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8855)


