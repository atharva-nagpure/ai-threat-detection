import torch
import numpy as np

class RobustnessEvaluator:
    def __init__(self, model, dataloader, device=None):
        self.model = model
        self.dataloader = dataloader
        self.device = device if device else next(model.parameters()).device
        self.model.eval()

    def evaluate(self, attack, max_batches=None):
        """
        Evaluates a model's robustness against a specific attack.
        Calculates pristine accuracy, Attack Success Rate (ASR), and Distortion.
        """
        total_samples = 0
        original_correct = 0
        successful_attacks = 0
        total_l2_distortion = 0.0
        
        batch_count = 0
        
        for images, labels in self.dataloader:
            if max_batches and batch_count >= max_batches:
                break
                
            images, labels = images.to(self.device), labels.to(self.device)
            batch_size = images.size(0)
            total_samples += batch_size
            
            # 1. Baseline: Check original predictions
            with torch.no_grad():
                outputs = self.model(images)
                _, orig_preds = torch.max(outputs, 1)
            
            # Mask of images the model correctly classified
            correct_mask = (orig_preds == labels)
            original_correct += correct_mask.sum().item()
            
            # We ONLY evaluate attacks on images the model previously understood
            if correct_mask.sum().item() == 0:
                batch_count += 1
                continue
                
            clean_images = images[correct_mask]
            clean_labels = labels[correct_mask]
            
            # 2. Trigger the adversarial attack mathematical generation
            adv_images = attack.generate(clean_images, clean_labels)
            
            # 3. Predict on the newly generated adversarial layer
            with torch.no_grad():
                adv_outputs = self.model(adv_images)
                _, adv_preds = torch.max(adv_outputs, 1)
            
            # 4. Calculate Attack Successes (Misclassification occurred)
            success_mask = (adv_preds != clean_labels)
            successful_attacks += success_mask.sum().item()
            
            # 5. Measure analytical L2 distortion required for the break
            if success_mask.sum().item() > 0:
                successful_clean = clean_images[success_mask]
                successful_adv = adv_images[success_mask]
                
                perturbations = successful_adv - successful_clean
                l2_dists = torch.norm(perturbations.view(perturbations.size(0), -1), p=2, dim=1)
                total_l2_distortion += l2_dists.sum().item()
                
            batch_count += 1
            
        original_accuracy = original_correct / total_samples if total_samples > 0 else 0
        asr = successful_attacks / original_correct if original_correct > 0 else 0
        avg_l2 = total_l2_distortion / successful_attacks if successful_attacks > 0 else 0
        
        return {
            "total_samples": total_samples,
            "original_accuracy": original_accuracy,
            "attack_success_rate": asr,
            "average_l2_distortion": avg_l2
        }
