import torch
import numpy as np

from preprocessing.normalization import normalize
from analysis.tumor_volume import compute_volume
from models.segmentation.tumor_segmentation_model import TumorSegmentationModel
from models.classification.tumor_classifier import TumorClassifier
from models.growth_prediction.tumor_growth_model import TumorGrowthPredictor
from utils.config import DEVICE

seg_model = TumorSegmentationModel().to(DEVICE)
clf_model = TumorClassifier().to(DEVICE)
growth_model = TumorGrowthPredictor().to(DEVICE)

seg_model.eval()
clf_model.eval()
growth_model.eval()


def run_pipeline(image):

    image = normalize(image)

    tensor = torch.tensor(image).unsqueeze(0).float().to(DEVICE)

    with torch.no_grad():
        mask = seg_model(tensor)

    mask_np = mask.squeeze().cpu().numpy()

    volume = compute_volume(mask_np)

    # Classification (dummy preprocessing)
    dummy_input = torch.randn(1, 3, 224, 224).to(DEVICE)

    with torch.no_grad():
        pred_class = clf_model(dummy_input)

    class_id = torch.argmax(pred_class).item()

    classes = ["Glioma", "Meningioma", "Pituitary"]
    tumor_type = classes[class_id]

    # Growth prediction
    seq = torch.tensor([[[volume]]]).float().to(DEVICE)

    with torch.no_grad():
        future_volume = growth_model(seq).item()

    return {
        "mask": mask_np,
        "volume": volume,
        "type": tumor_type,
        "future_volume": future_volume
    }