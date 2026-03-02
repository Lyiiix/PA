from collections import OrderedDict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from Module_Re import Residual,Self_Attn,CrossAttention,ECAAttention,SKAttention,ContextBlock,_DenseBlock


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )


class DownConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DownConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, groups=in_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        # 只保留实际用到的 ECAAttention
        self.eca = ECAAttention(kernel_size=3)

    def forward(self, x):
        x = self.conv(x)
        eca_feat = self.eca(x)
        return x, eca_feat


class UpConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UpConv, self).__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, output_padding=1,
                               groups=in_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.bn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.out_channels = out_channels

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return x


class Bottom(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Bottom, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)




class Res(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super(Res, self).__init__()

        # Encoder blocks
        self.enc_res1 = Residual(in_channels, 32)
        self.enc_res2 = Residual(32, 64)
        self.enc_res3 = Residual(64, 128)
        self.enc_res4 = Residual(128, 256)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottom_res = Residual(256, 512)

        # Decoder blocks
        self.dec_up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec_up4_res = Residual(512, 256)
        self.dec_up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec_up3_res = Residual(256, 128)
        self.dec_up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec_up2_res = Residual(128, 64)
        self.dec_up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec_up1_res = Residual(64, 32)

        self.final_conv = nn.Conv2d(32, out_channels, kernel_size=1)

        # Signal down-sampling
        self.signal_down1 = DownConv(64, 96)
        self.signal_down2 = DownConv(96, 160)
        self.signal_down3 = DownConv(160, 256)
        self.signal_down4 = DownConv(256, 384)
        self.signal_bottom = Bottom(384, 512)

        # Signal up-sampling
        self.signal_up1 = UpConv(512, 256)
        self.signal_up2 = UpConv(256, 128)
        self.signal_up3 = UpConv(128, 64)
        self.signal_up4 = UpConv(64, 32)

        self.signal_final = nn.Conv2d(32, 1, kernel_size=1)

        # Skip connection concatenations
        self.cat_1 = nn.Conv2d(256 + 384, 256, 1)
        self.cat_bn1 = nn.BatchNorm2d(256)
        self.cat_2 = nn.Conv2d(128 + 256, 128, 1)
        self.cat_bn2 = nn.BatchNorm2d(128)
        self.cat_3 = nn.Conv2d(64 + 160, 64, 1)
        self.cat_bn3 = nn.BatchNorm2d(64)
        self.cat_4 = nn.Conv2d(32 + 96, 32, 1)
        self.cat_bn4 = nn.BatchNorm2d(32)
        self.cat_relu = nn.ReLU(inplace=True)

        # Cross Attention
        self.cross_attention_1 = CrossAttention(256, 4)
        self.cross_attention_2 = CrossAttention(128, 4)
        self.cross_attention_3 = CrossAttention(64, 4)
        self.cross_attention_4 = CrossAttention(512, 4)

        # ECA Attention Modules
        self.eca_1 = ECAAttention()
        self.eca_2 = ECAAttention()
        self.eca_3 = ECAAttention()
        self.eca_4 = ECAAttention()

        # SKAttention Modules
        self.de_cbam1 = SKAttention(384)
        self.de_cbam2 = SKAttention(256)
        self.de_cbam3 = SKAttention(160)
        self.de_cbam4 = SKAttention(96)
        self.de_cbam5 = SKAttention(64)

        # Self Attention
        self.Self_attn = Self_Attn(512, 'relu')

        # FF modules
        self.gc = ContextBlock(inplanes=64, ratio=1. / 16., pooling_type='att')
        self.dense = _DenseBlock(4, 64, 4, 8, 0)
        self.conv = conv_block(96, 1)
        self.ff_conv = nn.Conv2d(32, 1, 1)

    def forward(self, y, x):
        # ------------------ Signal Encoding ------------------
        signal_down1 = self.de_cbam5(y)
        signal_down1, signal_cat1 = self.signal_down1(signal_down1)
        signal_down1 = self.pool(signal_down1)

        signal_down2 = self.de_cbam4(signal_down1)
        signal_down2, signal_cat2 = self.signal_down2(signal_down2)
        signal_down2 = self.pool(signal_down2)

        signal_down3 = self.de_cbam3(signal_down2)
        signal_down3, signal_cat3 = self.signal_down3(signal_down3)
        signal_down3 = self.pool(signal_down3)

        signal_down4 = self.de_cbam2(signal_down3)
        signal_down4, signal_cat4 = self.signal_down4(signal_down4)
        signal_down4 = self.pool(signal_down4)

        # ------------------ Image Encoding ------------------
        enc1 = self.enc_res1(x)
        enc_1 = self.eca_1(enc1)
        enc1p = self.pool(enc1)

        enc2 = self.enc_res2(enc1p)
        enc_2 = self.eca_2(enc2)
        enc2p = self.pool(enc2)

        enc3 = self.enc_res3(enc2p)
        enc_3 = self.eca_3(enc3)
        enc3p = self.pool(enc3)

        enc4 = self.enc_res4(enc3p)
        enc_4 = self.eca_4(enc4)
        enc4p = self.pool(enc4)

        # ------------------ Bottom / Bottleneck ------------------
        bottleneck = self.bottom_res(enc4p)
        bottleneck = bottleneck.flatten(2, 3).permute(2, 0, 1)

        signal_down4 = self.de_cbam1(signal_down4)
        bottom = self.signal_bottom(signal_down4)
        bottom = self.Self_attn(bottom)

        f = bottom
        f = f.flatten(2, 3).permute(2, 0, 1)
        bottleneck = self.cross_attention_4(bottleneck, f, f)
        bottleneck = bottleneck[0].permute(1, 2, 0).view(-1, 512, 8, 8)

        # ------------------ Signal Decoding ------------------
        signal_up1 = self.signal_up1(bottom, signal_cat4)
        signal_up1 = self.cat_relu(self.cat_bn1(self.cat_1(signal_up1)))

        signal_up2 = self.signal_up2(signal_up1, signal_cat3)
        signal_up2 = self.cat_relu(self.cat_bn2(self.cat_2(signal_up2)))

        signal_up3 = self.signal_up3(signal_up2, signal_cat2)
        signal_up3 = self.cat_relu(self.cat_bn3(self.cat_3(signal_up3)))

        signal_up4 = self.signal_up4(signal_up3, signal_cat1)
        signal_up4 = self.cat_relu(self.cat_bn4(self.cat_4(signal_up4)))

        out_signal = self.signal_final(signal_up4)

        # Flatten features for Cross Attention
        signal_feat4 = signal_up1.flatten(2, 3).permute(2, 0, 1)
        signal_feat3 = signal_up2.flatten(2, 3).permute(2, 0, 1)
        signal_feat2 = signal_up3.flatten(2, 3).permute(2, 0, 1)

        # ------------------ Image Decoding ------------------
        dec_up4 = self.dec_up4(bottleneck)
        dec_up4 = torch.cat([dec_up4, enc_4], dim=1)
        dec_up4 = self.dec_up4_res(dec_up4)

        dec_up4 = dec_up4.flatten(2, 3).permute(2, 0, 1)
        dec_up4 = self.cross_attention_1(dec_up4, signal_feat4, signal_feat4)
        dec_up4 = dec_up4[0].permute(1, 2, 0).view(-1, 256, 16, 16)

        dec_up3 = self.dec_up3(dec_up4)
        dec_up3 = torch.cat([dec_up3, enc_3], dim=1)
        dec_up3 = self.dec_up3_res(dec_up3)

        dec_up3 = dec_up3.flatten(2, 3).permute(2, 0, 1)
        dec_up3 = self.cross_attention_2(dec_up3, signal_feat3, signal_feat3)
        dec_up3 = dec_up3[0].permute(1, 2, 0).view(-1, 128, 32, 32)

        dec_up2 = self.dec_up2(dec_up3)
        dec_up2 = torch.cat([dec_up2, enc_2], dim=1)
        dec_up2 = self.dec_up2_res(dec_up2)

        dec_up2 = dec_up2.flatten(2, 3).permute(2, 0, 1)
        dec_up2 = self.cross_attention_3(dec_up2, signal_feat2, signal_feat2)
        dec_up2 = dec_up2[0].permute(1, 2, 0).view(-1, 64, 64, 64)

        dec_up1 = self.dec_up1(dec_up2)
        dec_up1 = torch.cat([dec_up1, enc_1], dim=1)
        dec_up1 = self.dec_up1_res(dec_up1)

        out_image = self.final_conv(dec_up1)

        # ------------------ Final Fusion ------------------
        dec = self.ff_conv(dec_up1)
        signal = self.ff_conv(signal_up4)
        out = torch.cat([dec_up1, signal_up4], 1)
        out = self.gc(out)
        out = self.dense(out)
        out = self.conv(out)
        out = dec + signal + out

        return out, out_image, out_signal