import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from torchvision.models import resnet18
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os
from tqdm import tqdm

class COVID19Dataset(Dataset):
    """COVID-19 X光数据集"""
    
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        self.labels = []
        self._load_data()
        
    def _load_data(self):
        """加载COVID-19数据集"""
        for class_name in ['Normal', 'COVID']:
            class_dir = os.path.join(self.root_dir, class_name)
            if os.path.exists(class_dir):
                class_idx = 0 if class_name == 'Normal' else 1
                for filename in os.listdir(class_dir):
                    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                        image_path = os.path.join(class_dir, filename)
                        self.images.append(image_path)
                        self.labels.append(class_idx)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image_path = self.images[idx]
        label = self.labels[idx]
        image = Image.open(image_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

class COVID19Classifier:
    def __init__(self, num_classes=2):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_classes = num_classes
        self.model = self._build_model()
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = None
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        
    def _build_model(self):
        """构建ResNet18模型"""
        model = resnet18(pretrained=True)
        
        # 冻结早期层
        for param in model.parameters():
            param.requires_grad = False
            
        # 替换最后的全连接层
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, self.num_classes)
        model.fc.weight.requires_grad = True
        model.fc.bias.requires_grad = True
        
        return model.to(self.device)
    
    def get_transforms(self):
        """定义数据转换"""
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        test_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        return train_transform, test_transform
    
    def load_data(self, data_path, batch_size=32):
        """加载COVID-19数据集"""
        train_transform, test_transform = self.get_transforms()
        
        # 加载训练集
        train_dir = os.path.join(data_path, 'train')
        train_dataset = COVID19Dataset(root_dir=train_dir, transform=train_transform)
        
        # 加载验证集
        val_dir = os.path.join(data_path, 'val')
        val_dataset = COVID19Dataset(root_dir=val_dir, transform=test_transform)
        
        self.train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        self.val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        print(f"训练样本: {len(train_dataset)}")
        print(f"验证样本: {len(val_dataset)}")
        
        return True
    
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in tqdm(self.train_loader, desc='Training'):
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100 * correct / total
        return epoch_loss, epoch_acc
    
    def validate(self):
        """验证模型"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in tqdm(self.val_loader, desc='Validating'):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100 * correct / total
        return epoch_loss, epoch_acc
    
    def train(self, num_epochs=25, learning_rate=0.001):
        """训练模型"""
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        print(f"训练设备: {self.device}")
        print(f"训练轮数: {num_epochs}")
        
        best_val_acc = 0.0
        
        for epoch in range(num_epochs):
            print(f'\nEpoch {epoch+1}/{num_epochs}')
            print('-' * 30)
            
            # 训练
            train_loss, train_acc = self.train_epoch()
            
            # 验证
            val_loss, val_acc = self.validate()
            
            # 存储指标
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            
            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'covid19_best_model.pth')
                print(f'新最佳模型已保存，验证准确率: {best_val_acc:.2f}%')
    

def main():
    """主函数"""
    print("COVID-19 X光图像分类训练")
    print("=" * 30)
    
    # 检查数据集
    data_path = "covid19_dataset"
    if not os.path.exists(data_path):
        print(f"数据集路径 {data_path} 不存在")
        return
    
    # 初始化分类器
    classifier = COVID19Classifier(num_classes=2)
    
    # 加载数据
    print("\n1. 加载数据集...")
    if classifier.load_data(data_path, batch_size=32):
        print("数据集加载成功!")
        
        # 训练模型
        print("\n2. 开始训练...")
        classifier.train(num_epochs=25, learning_rate=0.0001)
        
        print("\n训练完成!")
        print("生成的文件:")
        print("- covid19_best_model.pth - 最佳模型权重")

if __name__ == "__main__":
    main()