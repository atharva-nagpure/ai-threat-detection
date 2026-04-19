import torch

class ProjectedGradientDescent:
    def __init__(self, model, epsilon=0.1, alpha=0.01, num_iter=40):
        self.model = model
        self.epsilon = epsilon
        self.alpha = alpha
        self.num_iter = num_iter
        self.model.eval()

    def generate(self, images, labels, criterion=torch.nn.CrossEntropyLoss()):
        original_images = images.clone().detach().to(next(self.model.parameters()).device)
        perturbed_images = original_images.clone()
        labels = labels.to(next(self.model.parameters()).device)

        for _ in range(self.num_iter):
            perturbed_images.requires_grad = True
            outputs = self.model(perturbed_images)
            loss = criterion(outputs, labels)
            
            self.model.zero_grad()
            loss.backward()

            with torch.no_grad():
                adv_images = perturbed_images + self.alpha * perturbed_images.grad.sign()
                eta = torch.clamp(adv_images - original_images, min=-self.epsilon, max=self.epsilon)
                perturbed_images = torch.clamp(original_images + eta, min=0, max=1)

        return perturbed_images
