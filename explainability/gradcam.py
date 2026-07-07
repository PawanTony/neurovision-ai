from pytorch_grad_cam import GradCAM

def generate_cam(model, input_tensor, target_layer):

    cam = GradCAM(model=model, target_layers=[target_layer])
    heatmap = cam(input_tensor=input_tensor)

    return heatmap