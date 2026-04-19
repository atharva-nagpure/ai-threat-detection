import matplotlib.pyplot as plt
import numpy as np
import torch

def plot_adversarial_example(original, adversarial, original_class, adv_class, original_conf, adv_conf, class_names=None):
    """
    Plots the original image, the extracted perturbation, and the adversarial image.
    Expects PyTorch tensors defined in the bounds of [0, 1].
    """
    original = original.squeeze(0).cpu()
    adversarial = adversarial.squeeze(0).cpu()
    
    # Extract structural perturbation
    perturbation = adversarial - original
    
    # Normalize perturbation strictly for dramatic visual emphasis
    perturbation_np = perturbation.numpy()
    p_min, p_max = perturbation_np.min(), perturbation_np.max()
    perturbation_np = (perturbation_np - p_min) / (p_max - p_min + 1e-8)
    
    # Convert CHW -> HWC for matplotlib
    original_np = np.transpose(original.numpy(), (1, 2, 0))
    adversarial_np = np.transpose(adversarial.numpy(), (1, 2, 0))
    perturbation_np = np.transpose(perturbation_np, (1, 2, 0))

    # Format class labels
    orig_label = class_names[original_class] if class_names else str(original_class)
    adv_label = class_names[adv_class] if class_names else str(adv_class)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    
    # Original Image
    axes[0].imshow(original_np)
    axes[0].set_title(f"Original\nClass: {orig_label}\nConf: {original_conf*100:.1f}%", fontsize=12)
    axes[0].axis('off')
    
    # Perturbation
    axes[1].imshow(perturbation_np)
    axes[1].set_title("Perturbation\n(Magnified)", fontsize=12)
    axes[1].axis('off')
    
    # Adversarial Image
    axes[2].imshow(adversarial_np)
    axes[2].set_title(f"Adversarial\nClass: {adv_label}\nConf: {adv_conf*100:.1f}%", fontsize=12, color='red')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.show()
