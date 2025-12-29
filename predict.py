import torch
from torchvision.models import resnet18
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

def predict_image(image_path):
    """对单张图像进行COVID-19分类预测"""
    
    # 加载模型
    model = resnet18(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    
    try:
        model.load_state_dict(torch.load('covid19_best_model.pth', map_location='cpu'))
        model.eval()
    except FileNotFoundError:
        return None, None
    except Exception as e:
        return None, None
    
    # 预处理图像
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    try:
        # 加载图像
        image = Image.open(image_path).convert('RGB')
        # 预处理
        input_tensor = transform(image).unsqueeze(0)
        print(f"输入张量形状: {input_tensor.shape}")
        
    except FileNotFoundError:
        print(f"错误: 找不到图像文件 '{image_path}'")
        return None, None
    except Exception as e:
        print(f"处理图像时出错: {e}")
        return None, None
    
    # 进行预测
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class].item()
    
    # 输出结果
    class_names = ['正常', 'COVID-19']
    predicted_label = class_names[predicted_class]
    
    print(f"图像路径: {image_path}")
    print(f"预测类别: {predicted_label}")
    print(f"置信度: {confidence:.3f} ({confidence*100:.1f}%)")
    
    return predicted_class, confidence

if __name__ == "__main__":
    print("预测单张图像:")
    test_image = 'covid19_dataset/val/COVID/covid_val_001.jpg'
    predict_image(test_image)
