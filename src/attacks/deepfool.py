import torch

class DeepFool:
    def __init__(self, model, num_classes=10, overshoot=0.02, max_iter=50):
        self.model = model
        self.num_classes = num_classes
        self.overshoot = overshoot
        self.max_iter = max_iter
        self.model.eval()

    def generate(self, images, labels):
        device = next(self.model.parameters()).device
        images = images.clone().detach().to(device)
        labels = labels.to(device)
        batch_size = images.shape[0]
        
        adv_images = images.clone()
        
        for i in range(batch_size):
            image = adv_images[i:i+1].clone().requires_grad_(True)
            
            output = self.model(image)
            _, current_class = torch.max(output, 1)
            original_class = current_class[0].item()
            
            # Sort classes
            indices = torch.argsort(output[0], descending=True)
            
            w = torch.zeros(image.shape).to(device)
            r_tot = torch.zeros(image.shape).to(device)
            
            loop_i = 0
            while current_class[0].item() == original_class and loop_i < self.max_iter:
                output = self.model(image)
                
                output[0, indices[0]].backward(retain_graph=True)
                grad_orig = image.grad.data.clone()
                image.grad.zero_()
                
                min_w = float('inf')
                
                # Check distance to other classes' decision boundaries
                for k in range(1, min(self.num_classes, len(indices))):
                    target_class = indices[k]
                    output[0, target_class].backward(retain_graph=True)
                    grad_current = image.grad.data.clone()
                    image.grad.zero_()
                    
                    w_k = grad_current - grad_orig
                    f_k = output[0, target_class] - output[0, indices[0]]
                    
                    pert_k = abs(f_k) / (torch.norm(w_k.flatten()) + 1e-8)
                    
                    if pert_k < min_w:
                        min_w = pert_k
                        w = w_k
                
                r_i = (min_w + 1e-4) * w / (torch.norm(w.flatten()) + 1e-8)
                r_tot += r_i
                
                image = (image + (1 + self.overshoot) * r_i).clone().detach().requires_grad_(True)
                
                output_adv = self.model(image)
                _, current_class = torch.max(output_adv, 1)
                loop_i += 1
                
            adv_images[i:i+1] = torch.clamp((images[i:i+1] + (1 + self.overshoot) * r_tot), 0, 1)
            
        return adv_images
