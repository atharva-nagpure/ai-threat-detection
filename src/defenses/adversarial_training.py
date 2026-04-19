import torch

class AdversarialTrainer:
    def __init__(self, model, attack, dataloader, optimizer, criterion=torch.nn.CrossEntropyLoss(), adv_ratio=0.5):
        self.model = model
        self.attack = attack
        self.dataloader = dataloader
        self.optimizer = optimizer
        self.criterion = criterion
        self.adv_ratio = adv_ratio
        self.device = next(model.parameters()).device

    def train_epoch(self):
        """
        Executes one epoch of mixed adversarial training.
        """
        self.model.train()
        total_loss = 0.0
        correct_preds = 0
        total_samples = 0
        
        for images, labels in self.dataloader:
            images, labels = images.to(self.device), labels.to(self.device)
            batch_size = images.size(0)
            
            # Generation MUST happen in eval mode to prevent batch norm stat corruption 
            self.model.eval()
            adv_images = self.attack.generate(images, labels)
            
            self.model.train()
            self.optimizer.zero_grad()
            
            # Clean Forward Pass
            clean_outputs = self.model(images)
            clean_loss = self.criterion(clean_outputs, labels)
            
            # Adversarial Forward Pass
            adv_outputs = self.model(adv_images)
            adv_loss = self.criterion(adv_outputs, labels)
            
            # Mixed Objective Validation
            combined_loss = (1 - self.adv_ratio) * clean_loss + self.adv_ratio * adv_loss
            
            # Backpropagation
            combined_loss.backward()
            self.optimizer.step()
            
            total_loss += combined_loss.item() * batch_size
            
            # Track robustness improvement 
            _, preds = torch.max(adv_outputs, 1)
            correct_preds += (preds == labels).sum().item()
            total_samples += batch_size
            
        return {
            "epoch_loss": total_loss / total_samples,
            "adversarial_accuracy": correct_preds / total_samples
        }
