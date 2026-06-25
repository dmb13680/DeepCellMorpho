"""Aux functions to load SSL models """
import torch
from deepcellmorpho.models.dinos import util
from deepcellmorpho.models.dinos import vision_transformer 
import deepcellmorpho.models.itpn as models_itpn
import deepcellmorpho.models.mae.models_mae as models_mae
import torch.nn.functional as F

def load_mae_vit_base(checkpoint_path, device=None):
    """
    Load the MAE ViT-B16 model from a checkpoint.

    Args:
        checkpoint_path (str): Path to the checkpoint file.
        device (str or torch.device): Device to load the model on ('cpu' or 'cuda').

    Returns:
        torch.nn.Module: Loaded model in evaluation mode.
    """
    
    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        
    # Initialize the model
    model = models_mae.__dict__['mae_vit_base_patch16_dec512d8b'](norm_pix_loss=False, img_size=224)
    model.to(device)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model'], strict=False)

    # Set to evaluation mode
    model.eval()

    print('MAE ViT-B16 loaded!')
    return model



def load_itpn_model(checkpoint_path, device=None):
    """
    Load the iTPN HiViT-B16 model from a checkpoint.

    Args:
        checkpoint_path (str): Path to the checkpoint file.
        device (str or torch.device): Device to load the model on ('cpu' or 'cuda').

    Returns:
        torch.nn.Module: Loaded model in evaluation mode.
    """
    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        
    # Initialize the model
    model = models_itpn.__dict__['itpn_base_dec512d8b'](norm_pix_loss=False, img_size=224, patch_size=16)
    model.to(device)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model'], strict=False)

    # Set to evaluation mode
    model.eval()

    print('iTPN HiViT-B16 loaded!')
    return model



def load_dino_model(weights_path, device=None,patch_size=16):
    """
    Loads a model with given weights, freezes it, and prepares for inference.

    Args:
        weights_path (str): Path to the weights file (.pth).
        device (torch.device, optional): Device to load the model onto. Defaults to None.

    Returns:
        torch.nn.Module: The loaded, frozen model.
    """
    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    
    # Initialize the model architecture
    model = vision_transformer.vit_base(
        patch_size=patch_size,
        img_size=480,
        init_values=1,
        ffn_layer="swiglu",
        block_chunks=0,
    )
    
    # Load weights
    model.load_state_dict(torch.load(weights_path, map_location=device), strict=False)
    
    # Freeze parameters
    for p in model.parameters():
        p.requires_grad = False
    
    # Move to device
    model.to(device)
    model.eval()
    
    print('DINO ViT-B16 loaded!')
    return model


def load_dinov2_model(weights_path, device=None,patch_size=16):
    """
    Loads a model with given weights, freezes it, and prepares for inference.

    Args:
        weights_path (str): Path to the weights file (.pth).
        device (torch.device, optional): Device to load the model onto. Defaults to None.

    Returns:
        torch.nn.Module: The loaded, frozen model.
    """
    if device is None:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    
    # Initialize the model architecture
    model = vision_transformer.vit_base(
        patch_size=patch_size,
        img_size=480,
        init_values=1,
        ffn_layer="swiglu",
        block_chunks=0,
    )
    
    # Load weights
    model.load_state_dict(torch.load(weights_path, map_location=device), strict=False)
    
    # Freeze parameters
    for p in model.parameters():
        p.requires_grad = False
    
    # Move to device
    model.to(device)
    model.eval()
    
    print('DINOv2 ViT-B16 loaded!')
    return model