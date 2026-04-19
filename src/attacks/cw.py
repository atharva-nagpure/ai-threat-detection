import torch
import torch.optim as optim
import torch.nn.functional as F

class CarliniWagner:
    def __init__(self, model, c=1e-4, kappa=0, max_iterations=1000, learning_rate=0.01):
        self.model = model
        self.c = c
        self.kappa = kappa
        self.max_iterations = max_iterations
        self.learning_rate = learning_rate
        self.model.eval()

    def generate(self, images, labels):
        device = next(self.model.parameters()).device
        images = images.clone().detach().to(device)
        labels = labels.to(device)
        
        # Convert images to tanh space
        images_tanh = self._to_tanh_space(images)
        w = torch.zeros_like(images_tanh).to(device)
        w.requires_grad = True
        
        optimizer = optim.Adam([w], lr=self.learning_rate)
        
        for step in range(self.max_iterations):
            optimizer.zero_grad()
            
            # Adv images from w
            adv_images = self._from_tanh_space(w + images_tanh)
            
            # L2 distance
            l2_dist = torch.sum((adv_images - images) ** 2, dim=[1, 2, 3])
            
            # f(x) loss
            outputs = self.model(adv_images)
            f_loss = self._f_loss(outputs, labels)
            
            loss = torch.sum(l2_dist + self.c * f_loss)
            loss.backward()
            optimizer.step()
            
        adv_images = self._from_tanh_space(w + images_tanh).detach()
        return adv_images

    def _to_tanh_space(self, x):
        # Scale [0, 1] to [-1, 1] then atanh
        x = x * 2.0 - 1.0
        # clip to avoid infinity
        x = torch.clamp(x, -0.99999, 0.99999)
        return torch.atanh(x)
        
    def _from_tanh_space(self, w):
        # tanh to [-1, 1] then to [0, 1]
        x = torch.tanh(w)
        return (x + 1.0) / 2.0

    def _f_loss(self, outputs, labels):
        one_hot = F.one_hot(labels, num_classes=outputs.shape[1])
        
        # Real class output
        real = torch.sum(one_hot * outputs, dim=1)
        
        # Max of other class outputs
        other = torch.max((1.0 - one_hot) * outputs - (one_hot * 10000.0), dim=1)[0]
        
        # Untargeted: f(x) = max(real - other, -kappa)
        loss = torch.clamp(real - other, min=-self.kappa)
        return loss
