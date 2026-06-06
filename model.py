import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class UpBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_c, in_c // 2, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_c // 2 + out_c, out_c)
    def forward(self, x, skip):
        x = self.up(x)
        # padding if necessary
        diffY = skip.size()[2] - x.size()[2]
        diffX = skip.size()[3] - x.size()[3]
        x = nn.functional.pad(x, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)

class DrawGenModel(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        # Encoder: ResNet18
        encoder = resnet18(weights=ResNet18_Weights.DEFAULT)
        # We assume 3-channel input sketch, if 1-channel we could modify conv1, 
        # but let's stick to 3-channel so we can use pretrained weights out of the box.
        
        self.enc1 = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu) # 64 channels, 1/2 size
        self.pool = encoder.maxpool # 1/4 size
        self.enc2 = encoder.layer1 # 64 channels, 1/4 size
        self.enc3 = encoder.layer2 # 128 channels, 1/8 size
        self.enc4 = encoder.layer3 # 256 channels, 1/16 size
        self.enc5 = encoder.layer4 # 512 channels, 1/32 size
        
        # Classification Head
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        
        # Decoder: U-Net (Depth map estimation)
        # enc5 is 512, enc4 is 256, enc3 is 128, enc2 is 64, enc1 is 64
        self.up4 = UpBlock(512, 256) # -> 256 + 256 = 512? wait. in_c=512. up->256. cat with enc4(256) -> 512. conv->256
        self.up3 = UpBlock(256, 128)
        self.up2 = UpBlock(128, 64)
        self.up1 = UpBlock(64, 64)
        
        # Final upsample to match original image size (enc1 is 1/2 size, so one more upsample)
        self.final_up = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.final_conv = nn.Conv2d(32, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        p = self.pool(e1)
        e2 = self.enc2(p)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)
        
        # Classification
        gp = self.global_pool(e5)
        gp = gp.view(gp.size(0), -1)
        cls_out = self.fc(gp)
        
        # Decoder (Depth Map)
        d4 = self.up4(e5, e4)
        d3 = self.up3(d4, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)
        
        df = self.final_up(d1)
        depth_out = self.final_conv(df)
        depth_out = self.sigmoid(depth_out) # Depth values between 0 and 1
        
        return cls_out, depth_out

if __name__ == "__main__":
    model = DrawGenModel(num_classes=5)
    dummy_input = torch.randn(2, 3, 256, 256)
    cls_out, depth_out = model(dummy_input)
    print("Classification Output Shape:", cls_out.shape) # Should be (2, 5)
    print("Depth Map Output Shape:", depth_out.shape) # Should be (2, 1, 256, 256)
