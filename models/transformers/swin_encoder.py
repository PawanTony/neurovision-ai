from monai.networks.nets import SwinUNETR

def get_swin_encoder():

    model = SwinUNETR(
        img_size=(128,128,128),
        in_channels=4,
        out_channels=1,
        feature_size=48
    )

    return model