#!/usr/bin/env python3

import os
import sys
import argparse
import time
import datetime
import numpy as np
import json
import torch
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans
from dataset import CustomImageDataset
from transform import get_transforms
from utils import AverageMeter
from model import PGCL, DeepSVDD

def save_path(args):
    model_path = './save/DeepSVDD_models'
    save_time = str(datetime.datetime.now())
    tb_folder = os.path.join(model_path, save_time)

    if not os.path.isdir(tb_folder):
        os.makedirs(tb_folder)
    
    args.save_folder = tb_folder
    return tb_folder

def save_svdd_model(model, center, radius, radius_history, epoch, save_path):
    state = {
        'model': model.state_dict(),
        'center': center,
        'radius': radius,
        'radius_history': radius_history,
        'epoch': epoch
    }
    
    torch.save(state, save_path)
    return state

class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lr = optimizer.param_groups[0]['lr']
        
    def step(self, epoch):
        if epoch < self.warmup_epochs:
            lr_scale = epoch / self.warmup_epochs
            new_lr = self.base_lr * lr_scale
        else:
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))
            new_lr = self.min_lr + (self.base_lr - self.min_lr) * cosine_decay
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = new_lr

def set_loader(args):
    with open(args.pseudo_label_file, 'r') as file:
        train_label_dict = json.load(file)
    
    # Separate dataset into two groups based on pseudo-label values
    # Group A (label="1") and Group B (label="0") - true class assignment unknown
    train_a_dict = {}
    train_b_dict = {}
    for img_name, label in train_label_dict.items():
        if label == "1":
            train_a_dict[img_name] = label
        else:
            train_b_dict[img_name] = label
    
    weak_transform = get_transforms(name="weak", norm="imagenet", size=299)
    
    train_a_dataset = CustomImageDataset(train_a_dict, args.data_folder, weak_transform)
    train_b_dataset = CustomImageDataset(train_b_dict, args.data_folder, weak_transform)
    
    train_a_loader = DataLoader(train_a_dataset, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True)
    train_b_loader = DataLoader(train_b_dataset, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True)
    
    return train_a_loader, train_b_loader


def load_encoder(args):
    encoder = PGCL(pretrained_path=None)
    
    try:
        checkpoint = torch.load(args.pretrained_path)
        
        if 'model' in checkpoint:
            result = encoder.load_state_dict(checkpoint['model'], strict=False)
        else:
            result = encoder.load_state_dict(checkpoint, strict=False)
        
        missing_keys = result.missing_keys
        unexpected_keys = result.unexpected_keys
        print("Missing keys:", missing_keys)
        print("Unexpected keys:", unexpected_keys)
        
        if len(missing_keys) > 0:
            print(f"Warning: {len(missing_keys)} missing keys when loading model")
        if len(unexpected_keys) > 0:
            print(f"Warning: {len(unexpected_keys)} unexpected keys when loading model")
            
    except Exception as e:
        print(f"Error loading pretrained encoder: {str(e)}")
        print("Initializing model with random weights")
    
    encoder.eval()
    return encoder

def identify_spheres_by_cosine_spread(model_a, model_b):
    # Real samples typically have more concentrated distribution (smaller radius)
    is_a_real = model_a.radius < model_b.radius
    
    print(f"Model A - Radius: {model_a.radius:.4f}")
    print(f"Model B - Radius: {model_b.radius:.4f}")
    
    if is_a_real:
        print("\nBased on cosine distance spread, Model A identified as real sample hypersphere, Model B as fake sample hypersphere")
        return model_a, model_b
    else:
        print("\nBased on cosine distance spread, Model B identified as real sample hypersphere, Model A as fake sample hypersphere")
        return model_b, model_a

def train_alternating_deep_svdd(args):
    # Prepare data and models
    train_loader_a, train_loader_b = set_loader(args)
    encoder = load_encoder(args)
    
    model_a = DeepSVDD(encoder, feature_dim=256, pretrained=True)
    model_b = DeepSVDD(encoder, feature_dim=256, pretrained=True)
    
    if torch.cuda.is_available():
        model_a = model_a.cuda()
        model_b = model_b.cuda()
        cudnn.benchmark = True
    
    # Configure optimizers
    optimizer_a = torch.optim.Adam([
        {'params': model_a.adaptation_layer.parameters(), 'lr': args.learning_rate, 'weight_decay': args.weight_decay},
        {'params': model_a.feature_transform.parameters(), 'lr': args.learning_rate * 0.1, 'weight_decay': args.weight_decay * 0.5}
    ])

    optimizer_b = torch.optim.Adam([
        {'params': model_b.adaptation_layer.parameters(), 'lr': args.learning_rate * 0.8, 'weight_decay': args.weight_decay * 1.2},
        {'params': model_b.feature_transform.parameters(), 'lr': args.learning_rate * 0.08, 'weight_decay': args.weight_decay * 0.6}
    ])
    
    scheduler_a = WarmupCosineScheduler(optimizer_a, warmup_epochs=10, total_epochs=args.epochs, min_lr=args.min_lr)
    scheduler_b = WarmupCosineScheduler(optimizer_b, warmup_epochs=10, total_epochs=args.epochs, min_lr=args.min_lr)
    
    # Initialize hypersphere centers
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    center_a = model_a.init_center(train_loader_a, device)
    center_b = model_b.init_center(train_loader_b, device)
    
    radius_history_a = []
    radius_history_b = []
    last_epoch = 0
    
    # Main alternating training loop
    for epoch in range(1, args.epochs + 1):
        last_epoch = epoch
        print(f"\n--- Epoch {epoch}/{args.epochs} ---")
        
        start_time = time.time()
        
        # Train model
        train_epoch_one_model(model_a, train_loader_a, optimizer_a, center_a, center_b, epoch, args, "A")
        train_epoch_one_model(model_b, train_loader_b, optimizer_b, center_b, center_a, epoch, args, "B")
        
        # Update learning rates
        scheduler_a.step(epoch)
        scheduler_b.step(epoch)
        
        # Update centers
        center_a = update_center(model_a, train_loader_a, device, args)
        model_a.center = center_a
        center_b = update_center(model_b, train_loader_b, device, args)
        model_b.center = center_b
        
        # Ensure minimum distance between centers to prevent degeneration
        if model_a.center is not None and model_b.center is not None:
            center_a = model_a.center
            center_b = model_b.center
            similarity = F.cosine_similarity(center_a, center_b, dim=0)
            center_distance = 1.0 - similarity.item()
            
            min_distance = 0.4
            
            if center_distance < min_distance:
                adjust_factor = 0.5
                required_move = (min_distance - center_distance) * adjust_factor
                
                direction = center_a - center_b
                direction = F.normalize(direction, dim=0)
                
                model_a.center = F.normalize(center_a + direction * required_move, dim=0)
                model_b.center = F.normalize(center_b - direction * required_move, dim=0)

        # Update radii
        update_radius(model_a, train_loader_a, center_a, radius_history_a, epoch, args, "A")
        update_radius(model_b, train_loader_b, center_b, radius_history_b, epoch, args, "B")

        end_time = time.time()
        epoch_time = end_time - start_time
        print(f"Epoch {epoch} Total time: {epoch_time:.2f} seconds ({epoch_time/60:.2f} minutes)")

        # Save models
        save_file_a = os.path.join(args.save_folder, f'model_A_epoch_{epoch}.pth')
        save_svdd_model(model_a, center_a, model_a.radius, radius_history_a, epoch, save_file_a)
        
        save_file_b = os.path.join(args.save_folder, f'model_B_epoch_{epoch}.pth')
        save_svdd_model(model_b, center_b, model_b.radius, radius_history_b, epoch, save_file_b)
        
        print(f"Epoch {epoch}: Saved both Model A and Model B")
    
    # Load final model states
    print(f"\nLoading models from last epoch ({last_epoch})")
    
    checkpoint_a = torch.load(os.path.join(args.save_folder, f'model_A_epoch_{last_epoch}.pth'))
    model_a.load_state_dict(checkpoint_a['model'])
    model_a.center = checkpoint_a['center']
    model_a.radius = checkpoint_a['radius']
    
    checkpoint_b = torch.load(os.path.join(args.save_folder, f'model_B_epoch_{last_epoch}.pth'))
    model_b.load_state_dict(checkpoint_b['model'])
    model_b.center = checkpoint_b['center']
    model_b.radius = checkpoint_b['radius']
    
    return model_a, model_b


def train_epoch_one_model(model, train_loader, optimizer, own_center, other_center, epoch, args, class_type):
    """
    Train one model for one epoch
    Args:
        own_center: the center of current model's hypersphere
        other_center: the center of the other model's hypersphere
    """
    model.train()
    
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    
    end = time.time()
    
    for idx, (images, _, _) in enumerate(train_loader):
        data_time.update(time.time() - end)
        
        if torch.cuda.is_available():
            images = images.cuda(non_blocking=True)
        
        outputs = model(images)
        loss = deep_svdd_loss(outputs, own_center, other_center, args)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        losses.update(loss.item(), images.size(0))
        batch_time.update(time.time() - end)
        
        if (idx + 1) % 200 == 0:
            lr = optimizer.param_groups[0]['lr']
            print(f'Train {class_type} [{epoch}][{idx+1}/{len(train_loader)}] '
                  f'Time {batch_time.val:.3f} ({batch_time.avg:.3f}) '
                  f'Loss {losses.val:.4f} ({losses.avg:.4f}) '
                  f'LR {lr:.6f}')
            sys.stdout.flush()
    
    print(f"Epoch {epoch} Model {class_type} Average Loss: {losses.avg:.4f}")
    return losses

def deep_svdd_loss(outputs, own_center, other_center, args):
    """Combined Deep SVDD loss with contrastive learning"""
    # Base SVDD loss: pull samples closer to their own center
    similarities = F.cosine_similarity(outputs, own_center.unsqueeze(0), dim=0)
    distances = 1.0 - similarities
    base_loss = torch.mean(distances)
    
    # Center separation loss: encourage two centers to move apart
    center_similarity = F.cosine_similarity(own_center, other_center, dim=0)
    center_distance = 1.0 - center_similarity
    center_loss = torch.exp(-5.0 * center_distance)

    # Contrastive loss: ensure samples are closer to own center than to other center
    other_similarities = F.cosine_similarity(outputs, other_center.unsqueeze(0), dim=1)
    other_distances = 1.0 - other_similarities
    margin = 2.0
    contrastive_loss = F.relu(distances - other_distances + margin)

    loss = (1.0 * base_loss + 0.6 * torch.mean(contrastive_loss) + 0.8 * center_loss)
    return loss

def update_center(model, loader, device, args):
    model.eval()
    all_features = []
    
    # Collect all feature vectors
    with torch.no_grad():
        for images, _, _ in loader:
            if torch.cuda.is_available():
                images = images.cuda(non_blocking=True)
            
            features = model(images)
            all_features.append(features.cpu().numpy())
    
    # Merge features and perform K-means++ clustering
    all_features_np = np.vstack(all_features)
    kmeans = KMeans(n_clusters=1, init='k-means++', n_init=10, random_state=42)
    kmeans.fit(all_features_np)
    
    # Get cluster center and normalize
    new_center = torch.tensor(kmeans.cluster_centers_[0], dtype=torch.float32, device=device)
    new_center = F.normalize(new_center, dim=0)
    
    # Momentum update strategy
    if model.center is None:
        updated_center = new_center
    else:
        # center = momentum * old_center + (1-momentum) * new_center
        updated_center = args.center_momentum * model.center + (1 - args.center_momentum) * new_center
        # Re-normalize to ensure staying on unit sphere
        updated_center = F.normalize(updated_center, dim=0)
    
    return updated_center

def update_radius(model, train_loader, center, radius_history, epoch, args, class_type):
    model.eval()
    all_distances = []

    # Calculate cosine distances from all samples to center
    with torch.no_grad():
        for images, _, _ in train_loader:
            if torch.cuda.is_available():
                images = images.cuda(non_blocking=True)
            
            features = model(images)
            similarities = F.cosine_similarity(features, center.unsqueeze(0), dim=1)
            batch_distances = 1.0 - similarities  # cosine_distance = 1 - cosine_similarity
            all_distances.extend(batch_distances.cpu().numpy())
        
        # Calculate new radius using percentile
        percentile = args.percentile
        new_radius = np.percentile(all_distances, percentile)
        
        # Smooth radius update
        smooth_factor = args.smooth_factor
        if not radius_history:
            model.radius = new_radius
        else:
            # Exponential moving average update
            model.radius = (1 - smooth_factor) * model.radius + smooth_factor * new_radius
        
        # Record radius change history
        radius_history.append(model.radius)

def args_func():
    parser = argparse.ArgumentParser('Arguments for Deep SVDD training')

    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--data_folder', type=str, default='/home/dataset')
    parser.add_argument('--pseudo_label_file', type=str, default='/home/yourpath/pseudo_label.json')
    parser.add_argument('--pretrained_path', type=str, default='/home/Xception_pretrained.pth')
    parser.add_argument('--learning_rate', type=float, default=5e-5)
    parser.add_argument('--weight_decay', type=float, default=6e-4)
    parser.add_argument('--min_lr', type=float, default=4e-7, help='minimum learning rate for scheduler')
    parser.add_argument('--percentile', type=float, default=90, help='percentile threshold for radius calculation (higher values create larger spheres)')
    parser.add_argument('--smooth_factor', type=float, default=0.4, help='smoothing factor for radius updates (0-1, higher values cause faster radius changes)')
    parser.add_argument('--center_momentum', type=float, default=0.5, help='momentum factor for center updates (0-1, higher values preserve more of the old center)')
    
    args = parser.parse_args()
    return args

def main():
    args = args_func()
    save_folder = save_path(args)
    
    print("\n=== Stage 1: Train two hyperspheres using alternating training ===")
    model_a, model_b = train_alternating_deep_svdd(args)
    
    print("\n=== Stage 2: Distinguish real and fake hyperspheres ===")
    real_model, fake_model = identify_spheres_by_cosine_spread(model_a, model_b)
    
    # Save identification results
    identification_result = {
        "real_model_class_type": "A" if real_model is model_a else "B",
        "fake_model_class_type": "B" if real_model is model_a else "A",
        "real_model_radius": float(real_model.radius),
        "fake_model_radius": float(fake_model.radius)
    }
    
    with open(os.path.join(save_folder, 'sphere_identification.json'), 'w') as f:
        json.dump(identification_result, f, indent=4)
    
    print("\nTraining completed!")

if __name__ == "__main__":
    main()