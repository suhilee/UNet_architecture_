import torch
import torch.nn as nn


class convolution_block(nn.Module):
    def __init__(self,input_channel_size, output_channel_size):
        super().__init__()
        
        self.conv1 = nn.Conv2d(input_channel_size, output_channel_size, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(output_channel_size)
        
        self.conv2 = nn.Conv2d(output_channel_size, output_channel_size, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(output_channel_size)
        
        self.relu = nn.ReLU()
        
    def forward(self,input_tensor):
        x = self.conv1(input_tensor)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        
        return x
    


class encoder_block(nn.Module):
    def __init__(self, input_c_s, output_c_s):
        super().__init__()
        
        self.conv = convolution_block(input_c_s, output_c_s)
        self.max_pool = nn.MaxPool2d((2,2))
        
    def forward(self,input_tensor):
        x = self.conv(input_tensor)
        p = self.max_pool(x)
        
        return x, p
    

class decoder_block(nn.Module):
    def __init__(self, input_c_s, output_c_s):
        super().__init__()
        
        self.up_conv = nn.ConvTranspose2d(input_c_s,output_c_s,kernel_size=2,stride=2,padding=0)
        self.conv = convolution_block(2*output_c_s, output_c_s)
        
    def forward(self, input_tensor, skip_connection):
        x = self.up_conv(input_tensor)
        x = torch.cat([x, skip_connection], axis=1)
        x = self.conv(x)
        
        return x
        
        
class U_NET(nn.Module):
    def __init__(self):
        super().__init__()
        
        '''ENCODERS'''
        self.encoder1 = encoder_block(3, 64)
        self.encoder2 = encoder_block(64,128)
        self.encoder3 = encoder_block(128,256)
        self.encoder4 = encoder_block(256,512)
        
        '''BOTTLENECK'''
        self.b = convolution_block(512,1024)
        
        '''DECODER'''
        self.decoder1 = decoder_block(1024,512)
        self.decoder2 = decoder_block(512,256)
        self.decoder3 = decoder_block(256,128)
        self.decoder4 = decoder_block(128,64)
        
        '''classifier'''
        self.output = nn.Conv2d(64, 1, kernel_size=1, padding=0)
          
    def forward(self, input_tensor):
        '''ENCODER'''
        skip1, pool1 = self.encoder1(input_tensor)
        skip2, pool2 = self.encoder2(pool1)
        skip3, pool3 = self.encoder3(pool2)
        skip4, pool4 = self.encoder4(pool3)
        
        '''BOTTLENECK'''
        pool5 = self.b(pool4)
        # print(skip1.shape, skip2.shape, skip3.shape, skip4.shape)
        # print(pool5.shape)
        
        ''''DECODER'''
        d1 = self.decoder1(pool5, skip4)
        d2 = self.decoder2(d1, skip3)
        d3 = self.decoder3(d2, skip2)
        d4 = self.decoder4(d3, skip1)
        
        '''OUTPUT'''
        outputs = self.output(d4)
        
        return outputs
        


if __name__ == "__main__":
    
    x = torch.randn((2,3,512,512))
    # print(x.shape)
    f = U_NET()
    y = f.forward(x)
    # print(x.shape)
    # print(x.shape)
    # print(y.shape)