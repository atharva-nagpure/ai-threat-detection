import torch

class FastGradientSignMethod:
    def __init__(self, model, epsilon=0.1):
        self.model = model
        self.epsilon = epsilon
        self.model.eval()

    def generate(self, images, labels, criterion=torch.nn.CrossEntropyLoss()):
        images = images.clone().detach().to(next(self.model.parameters()).device)
        labels = labels.to(next(self.model.parameters()).device)
        images.requires_grad = True

        outputs = self.model(images)
        loss = criterion(outputs, labels)
        self.model.zero_grad()
        loss.backward()

        data_grad = images.grad.data
        sign_data_grad = data_grad.sign()
        perturbed_image = images + self.epsilon * sign_data_grad
        perturbed_image = torch.clamp(perturbed_image, 0, 1)

        return perturbed_image
