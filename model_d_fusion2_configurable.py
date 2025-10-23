import math
import torch
import torch.nn as nn
import numpy as np
from gaussian_entropy_model import Distribution_for_entropy2
from balle2017 import gdn
from channel import Channel


class ConvBlock2d(nn.Module):
    """Reusable 2D convolutional block with activation"""
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=2, padding=2, 
                 activation='relu', transpose=False):
        super(ConvBlock2d, self).__init__()
        if transpose:
            self.conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=kernel_size, 
                                          stride=stride, padding=padding, output_padding=1)
        else:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, 
                                 stride=stride, padding=padding)
        
        if activation.lower() == 'gdn':
            self.activation = gdn.GDN(out_channels, inverse=transpose)
        elif activation.lower() == 'relu':
            self.activation = nn.ReLU()
        else:
            self.activation = nn.ReLU()
    
    def forward(self, x):
        return self.activation(self.conv(x))


class ConvBlock1d(nn.Module):
    """Reusable 1D convolutional block with activation"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, activation='relu'):
        super(ConvBlock1d, self).__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, 
                             stride=stride, padding=padding)
        
        if activation.lower() == 'gdn':
            self.activation = gdn.GDN(out_channels)
        elif activation.lower() == 'relu':
            self.activation = nn.ReLU()
        else:
            self.activation = nn.ReLU()
    
    def forward(self, x):
        return self.activation(self.conv(x))


class DynamicEncoder(nn.Module):
    """Dynamically configurable encoder"""
    def __init__(self, config, is_right=False):
        super(DynamicEncoder, self).__init__()
        self.num_layers = config.get('encoder_layers', 3)
        self.in_channels = config.get('num_features', 3)
        self.filter_base = config.get('filter_base', 256)
        self.kernel_size = config.get('kernel_size', 5)
        self.stride = config.get('stride', 2)
        self.latent_channels = config.get('latent_channels', 128)
        self.activation = config.get('activation', 'relu')
        
        # Build dynamic encoder layers
        self.conv_blocks = nn.ModuleList()
        in_ch = self.in_channels
        out_ch = self.filter_base
        
        # Main encoder conv layers
        for i in range(self.num_layers):
            self.conv_blocks.append(
                ConvBlock2d(in_ch, out_ch, kernel_size=self.kernel_size, 
                           stride=self.stride, padding=self.kernel_size//2, 
                           activation=self.activation)
            )
            in_ch = out_ch
        
        # Final 1D conv to latent space
        self.conv_final = ConvBlock1d(in_ch, self.latent_channels, kernel_size=3, 
                                      stride=1, padding=1, activation=self.activation)
    
    def forward(self, x):
        # Pass through all conv blocks
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        
        # Reshape to 1D and apply final conv
        B, C, H, W = x.size()
        x = torch.reshape(x, shape=(B, C, H * W))
        x = self.conv_final(x)
        
        # Reshape back to 2D
        B, C2, H2 = x.size()
        x = torch.reshape(x, shape=(B, C2, H, W))
        return x


class DynamicDecoder(nn.Module):
    """Dynamically configurable decoder"""
    def __init__(self, config):
        super(DynamicDecoder, self).__init__()
        self.num_layers = config.get('decoder_layers', 3)
        self.out_channels = config.get('num_features', 3)
        self.filter_base = config.get('filter_base', 256)
        self.kernel_size = config.get('kernel_size', 5)
        self.stride = config.get('stride', 2)
        self.latent_channels = config.get('latent_channels', 128)
        self.activation = config.get('activation', 'relu')
        
        # Left branch decoder
        self.conv_blocks_l = nn.ModuleList()
        self.conv_blocks_r = nn.ModuleList()
        
        in_ch = self.latent_channels
        out_ch = self.filter_base
        
        # Build dynamic decoder layers for both left and right
        for i in range(self.num_layers):
            self.conv_blocks_l.append(
                ConvBlock2d(in_ch, out_ch, kernel_size=self.kernel_size,
                           stride=self.stride, padding=self.kernel_size//2,
                           activation=self.activation, transpose=True)
            )
            self.conv_blocks_r.append(
                ConvBlock2d(in_ch, out_ch, kernel_size=self.kernel_size,
                           stride=self.stride, padding=self.kernel_size//2,
                           activation=self.activation, transpose=True)
            )
            in_ch = out_ch
        
        # Final output layers
        self.final_conv_l = ConvBlock1d(in_ch, self.out_channels, kernel_size=3,
                                        stride=1, padding=1, activation=self.activation)
        self.final_conv_r = ConvBlock1d(in_ch, self.out_channels, kernel_size=3,
                                        stride=1, padding=1, activation=self.activation)
    
    def decode_branch(self, x, conv_blocks, final_conv):
        # Pass through all transpose conv blocks
        for conv_block in conv_blocks:
            x = conv_block(x)
        
        # Reshape to 1D and apply final conv
        B, C, H, W = x.size()
        x = torch.reshape(x, shape=(B, C, H * W))
        x = final_conv(x)
        
        # Reshape back to 2D
        B, C2, H2 = x.size()
        x = torch.reshape(x, shape=(B, C2, H, W))
        return x
    
    def forward(self, x_l, x_r):
        out_l = self.decode_branch(x_l, self.conv_blocks_l, self.final_conv_l)
        out_r = self.decode_branch(x_r, self.conv_blocks_r, self.final_conv_r)
        return out_l, out_r


class HyperEncoder(nn.Module):
    """Dynamically configurable hyper encoder"""
    def __init__(self, config):
        super(HyperEncoder, self).__init__()
        self.num_layers = config.get('hyper_layers', 2)
        self.latent_channels = config.get('latent_channels', 128)
        self.filter_base = config.get('filter_base', 256)
        self.kernel_size = config.get('hyper_kernel_size', 5)
        self.activation = config.get('activation', 'relu')
        
        self.conv_blocks = nn.ModuleList()
        
        # First layer: from latent to filters
        self.abs = nn.Module()  # For torch.abs
        
        in_ch = self.latent_channels
        out_ch = self.latent_channels
        
        # Build dynamic hyper encoder
        for i in range(self.num_layers):
            self.conv_blocks.append(
                ConvBlock2d(in_ch, out_ch, kernel_size=self.kernel_size,
                           stride=2, padding=self.kernel_size//2,
                           activation=self.activation)
            )
            in_ch = out_ch
    
    def forward(self, x):
        x = torch.abs(x)
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        return x


class HyperDecoder(nn.Module):
    """Dynamically configurable hyper decoder"""
    def __init__(self, config):
        super(HyperDecoder, self).__init__()
        self.num_layers = config.get('hyper_layers', 2)
        self.latent_channels = config.get('latent_channels', 128)
        self.filter_base = config.get('filter_base', 256)
        self.kernel_size = config.get('hyper_kernel_size', 5)
        self.activation = config.get('activation', 'relu')
        
        self.conv_blocks = nn.ModuleList()
        
        in_ch = self.latent_channels
        out_ch = self.latent_channels
        
        # Build dynamic hyper decoder (transpose)
        for i in range(self.num_layers - 1):
            self.conv_blocks.append(
                ConvBlock2d(in_ch, out_ch, kernel_size=self.kernel_size,
                           stride=2, padding=self.kernel_size//2,
                           activation=self.activation, transpose=True)
            )
            in_ch = out_ch
        
        # Final layer outputs 2x latent channels for mean and variance
        self.conv_blocks.append(
            ConvBlock2d(in_ch, self.latent_channels * 2, kernel_size=3,
                       stride=1, padding=1, activation=self.activation, transpose=False)
        )
    
    def forward(self, x):
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        return x


class Fusion(nn.Module):
    """Cross-view fusion module"""
    def __init__(self, N):
        super(Fusion, self).__init__()
        self.N = N
        self.M = int(256)
        self.Wq = nn.Parameter(torch.zeros(self.M, self.M))
        self.Wv = nn.Parameter(torch.zeros(self.M, self.M))
        self.Wk = nn.Parameter(torch.zeros(self.M, self.M))
        self.Wo = nn.Parameter(torch.zeros(self.M, self.M))
        torch.nn.init.kaiming_normal_(self.Wq, a=math.sqrt(5))
        torch.nn.init.kaiming_normal_(self.Wv, a=math.sqrt(5))
        torch.nn.init.kaiming_normal_(self.Wk, a=math.sqrt(5))
        torch.nn.init.kaiming_normal_(self.Wo, a=math.sqrt(5))
        self.ln1 = nn.LayerNorm(self.M)
        self.ln2 = nn.LayerNorm(self.M)
        self.softmax = nn.Softmax()
        self.conv1r = nn.Conv1d(self.N, 256, kernel_size=3, stride=1, padding=1)
        self.conv1l = nn.Conv1d(self.N, 256, kernel_size=3, stride=1, padding=1)

    def forward(self, x_l, x_r):
        B, C, H, W = x_l.size()
        x_l = torch.reshape(x_l, shape=(B, C, H * W))
        x_r = torch.reshape(x_r, shape=(B, C, H * W))
        x_l = self.conv1l(x_l)
        x_r = self.conv1r(x_r)
        B, C2, H2 = x_l.size()
        x_l = x_l.permute(0, 2, 1)  # B, H*W, C
        x_r = x_r.permute(0, 2, 1)  # B, H*W, C
        x_ln_l = self.ln1(x_l)
        x_ln_r = self.ln2(x_r)
        Q_l = torch.matmul(x_ln_l, self.Wq)
        Q_r = torch.matmul(x_ln_r, self.Wq)
        K_l = torch.matmul(x_ln_l, self.Wk)
        K_r = torch.matmul(x_ln_r, self.Wk)
        V_l = torch.matmul(x_ln_l, self.Wv)
        V_r = torch.matmul(x_ln_r, self.Wv)

        A_l = torch.matmul(Q_l, K_r.transpose(1, 2))
        A_r = torch.matmul(Q_r, K_l.transpose(1, 2))

        out_l = torch.matmul(self.softmax(A_l/math.sqrt(C)), V_l)
        out_l = torch.matmul(out_l, self.Wo)
        out_l = x_l + out_l

        out_r = torch.matmul(self.softmax(A_r / math.sqrt(C)), V_r)
        out_r = torch.matmul(out_r, self.Wo)
        out_r = x_r + out_r

        out_l = out_l.permute(0, 2, 1)
        out_r = out_r.permute(0, 2, 1)
        out_l = torch.reshape(out_l, shape=(B, C2, H, W))
        out_r = torch.reshape(out_r, shape=(B, C2, H, W))

        return out_l, out_r


class Scaler(nn.Module):
    """Quantization scaler"""
    def __init__(self, channels):
        super(Scaler, self).__init__()
        self.bias = nn.Parameter(torch.zeros([1, channels, 1, 1]))
        self.factor = nn.Parameter(torch.ones([1, channels, 1, 1]))

    def compress(self, x):
        return self.factor * (x - self.bias)

    def decompress(self, x):
        return self.bias + x / self.factor


class ImageCodingConfigurable(nn.Module):
    """Configurable stereo image compression model"""
    def __init__(self, config):
        super(ImageCodingConfigurable, self).__init__()
        
        # Store config for reference
        self.config = config
        self.latent_channels = config.get('latent_channels', 128)
        
        # Build model components
        self.encoder_l = DynamicEncoder(config, is_right=False)
        self.encoder_r = DynamicEncoder(config, is_right=True)
        self.decoder = DynamicDecoder(config)
        self.hyper_enc = HyperEncoder(config)
        self.hyper_dec = HyperDecoder(config)
        self.channel = Channel(5)

    def add_noise(self, x):
        noise = np.random.uniform(-0.5, 0.5, x.size())
        noise = torch.Tensor(noise).cuda()
        return x + noise

    def forward(self, x_l, x_r):
        # Encode both views
        y_main_l = self.encoder_l(x_l)
        y_main_r = self.encoder_r(x_r)
        
        # Channel transmission (simulated)
        channel_output_l, channel_usage_l = self.channel.forward(y_main_l)
        channel_output_r, channel_usage_r = self.channel.forward(y_main_r)
        
        # Decode both views
        output_l, output_r = self.decoder(channel_output_l, channel_output_r)
        
        return output_l, output_r


# For backward compatibility: keep original class names
class Image_coding(ImageCodingConfigurable):
    """Alias for backward compatibility"""
    def __init__(self, M, N2, num_features=3, M1=256):
        # Create minimal config
        config = {
            'num_features': num_features,
            'filter_base': M1,
            'latent_channels': N2,
            'encoder_layers': 3,
            'decoder_layers': 3,
            'hyper_layers': 2,
            'kernel_size': 5,
            'stride': 2,
            'hyper_kernel_size': 5,
            'activation': 'relu'
        }
        super().__init__(config)
