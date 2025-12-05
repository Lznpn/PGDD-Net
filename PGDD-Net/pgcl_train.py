#!/usr/bin/env python3

import os
import sys
import argparse
import time
import datetime
import numpy as np
import json
import torch
import torch.backends.cudnn as cudnn
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import AverageMeter
import torch.nn.functional as F
from model import PGCL
from loss import PGCLoss
from transform import TwoCropTransformAsymmetric, get_transforms
from dataset import CustomImageDataset

def set_loader(args):
    # Load pseudo labels
    with open(args.pseudo_label_file, 'r') as file:
        train_pseudo_label_dict = json.load(file)
    
    # Create dual transforms for contrastive learning
    weak_transform = get_transforms(name="weak", norm="imagenet", size=299)
    strong_transform = get_transforms(name="strong", norm="imagenet", size=299)
    train_transform = TwoCropTransformAsymmetric(weak_transform, strong_transform)
    
    train_dataset = CustomImageDataset(train_pseudo_label_dict, args.data_folder, train_transform)
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True)
    
    return train_loader

def set_model(args):
    model = PGCL(pretrained_path=args.pretrained_path)
    criterion = PGCLoss(momentum=0.995, weak_view_weight=args.weak_view_weight)
    
    if torch.cuda.is_available():
        model = model.cuda()
        criterion = criterion.cuda()
        
        # Enable multi-GPU training if available
        if torch.cuda.device_count() > 1:
            print(f"Using {torch.cuda.device_count()} GPUs for training")
            model = torch.nn.DataParallel(model)
        else:
            print("Using single GPU for training")
            
        cudnn.benchmark = True
    return model, criterion

class WarmupCosineScheduler:
    """Learning rate scheduler with warmup followed by cosine annealing"""
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=5e-7):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = 5e-7
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        
    def step(self, epoch):
        if epoch < self.warmup_epochs:
            # Linear warmup phase
            lr_scale = epoch / self.warmup_epochs
            for i, group in enumerate(self.optimizer.param_groups):
                group['lr'] = self.base_lrs[i] * lr_scale
        else:
            # Cosine annealing phase
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))
            for i, group in enumerate(self.optimizer.param_groups):
                group['lr'] = self.min_lr + (self.base_lrs[i] - self.min_lr) * cosine_decay


def initialize_prototypes(model, criterion, train_loader, args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Collect all unique labels from the dataset
    all_labels_set = set()
    for _, labels, _ in train_loader:
        for label in labels.unique().tolist():
            all_labels_set.add(label)
    
    unique_labels = torch.tensor(sorted(list(all_labels_set)), device=device)
    num_classes = len(unique_labels)
    
    # Initialize accumulators
    feature_dim = None
    accumulated_weak_sums = None
    accumulated_strong_sums = None
    label_counts = torch.zeros(num_classes, device=device)
    
    # Extract features from entire dataset
    model.eval()
    with torch.no_grad():
        for idx, (images, labels, _) in enumerate(train_loader): 
            # Concatenate weak and strong views
            images_concat = torch.cat([images[0], images[1]], dim=0)
            if torch.cuda.is_available():
                images_concat = images_concat.cuda(non_blocking=True)
                labels = labels.cuda(non_blocking=True)
            
            # Extract normalized features
            _, features = model(images_concat)
            
            # Split into weak and strong view features
            bsz = labels.shape[0]
            weak_features, strong_features = features.split([bsz, bsz])
            
            # Initialize accumulators on first batch
            if feature_dim is None:
                feature_dim = weak_features.size(1)
                accumulated_weak_sums = torch.zeros((num_classes, feature_dim), device=device)
                accumulated_strong_sums = torch.zeros((num_classes, feature_dim), device=device)
            
            # Accumulate features for each class
            for i, label_val in enumerate(unique_labels):
                mask = (labels == label_val)
                if mask.sum() > 0:
                    accumulated_weak_sums[i] += weak_features[mask].sum(0)
                    accumulated_strong_sums[i] += strong_features[mask].sum(0)
                    label_counts[i] += mask.sum().float()
    
    # Compute final prototypes using weighted combination
    prototypes = torch.zeros((num_classes, feature_dim), device=device)
    for i in range(num_classes):
        if label_counts[i] > 0:
            weak_mean = accumulated_weak_sums[i] / label_counts[i]
            strong_mean = accumulated_strong_sums[i] / label_counts[i]
            weighted_proto = criterion.weak_view_weight * weak_mean + (1 - criterion.weak_view_weight) * strong_mean
            prototypes[i] = F.normalize(weighted_proto, dim=0)
    
    # Update criterion with new prototypes
    criterion.prototypes = prototypes
    criterion.label_counts = label_counts
    criterion.available_labels = unique_labels
    criterion.initialized = True
    
    print(f"Initialized {num_classes} prototypes ~")
    model.train()


def train(train_loader, model, criterion, optimizer, epoch, args):
    """Training for one epoch"""
    model.train()

    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()

    skipped_batches = 0
    total_batches = 0

    end = time.time()
    for idx, (images, labels, _) in enumerate(train_loader):
        total_batches += 1

        # Skip batches with insufficient class diversity
        unique_labels_in_batch = torch.unique(labels)
        if len(unique_labels_in_batch) < 2:
            print(f"Warning: Batch {idx} only contains {len(unique_labels_in_batch)} class(es), skipping...")
            continue

        label_counts = torch.bincount(labels)
        min_count = label_counts.min().item()
        
        if min_count < 3:
            print(f"Warning: Batch {idx} has too few samples for minority class ({min_count}), skipping...")
            skipped_batches += 1
            continue

        data_time.update(time.time() - end)

        images = torch.cat([images[0], images[1]], dim=0)
        if torch.cuda.is_available():
            images = images.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)

        bsz = labels.shape[0]

        # Forward pass through model
        _, features = model(images)
        f1, f2 = torch.split(features, [bsz, bsz], dim=0)
        features = torch.cat([f1.unsqueeze(1), f2.unsqueeze(1)], dim=1)
        
        # Compute loss
        loss = criterion(features, labels)

        losses.update(loss.item(), bsz)

        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

        # Print training progress
        if (idx + 1) % 200 == 0:
            print('Train: [{0}][{1}/{2}]\t'
                'BT {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                'Loss {loss.val:.3f} ({loss.avg:.3f})'.format(
                epoch, idx + 1, len(train_loader), batch_time=batch_time, loss=losses))
            sys.stdout.flush()

    if skipped_batches > 0:
        print(f"Epoch {epoch}: Skipped {skipped_batches}/{total_batches} batches due to class imbalance")

    return losses.avg

def save_path():
    save_folder = './save/PGCL_models'
    save_time = str(datetime.datetime.now())

    tb_folder = os.path.join(save_folder, save_time)

    if not os.path.isdir(tb_folder):
        os.makedirs(tb_folder)

    return tb_folder

def args_func():
    parser = argparse.ArgumentParser('argument for prototype guided contrastive learning')

    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--data_folder', type=str, default='/home/dataset')
    parser.add_argument('--pseudo_label_file', type=str, default='/home/pseudo_label.json')
    parser.add_argument('--pretrained_path', type=str, default='/home/Xception_pretrained.pth')
    parser.add_argument('--weak_view_weight', type=float, default=0.75, help='weight for weak view in prototype computation')
    parser.add_argument('--learning_rate', type=float, default=2.0e-5, help='learning rate for projection head')
    parser.add_argument('--backbone_lr', type=float, default=2.0e-6, help='learning rate for backbone')
    parser.add_argument('--weight_decay', type=float, default=3.0e-3, help='weight decay for backbone')
    parser.add_argument('--proj_weight_decay', type=float, default=3.0e-2, help='weight decay for projection head')
    
    args = parser.parse_args()
    return args

def main():
    args = args_func()
    
    # Build data loader
    train_loader = set_loader(args)

    # Build model and criterion
    model, criterion = set_model(args)

    # Create parameter groups with different learning rates
    backbone_params = []
    projection_head_params = []
    
    for name, param in model.named_parameters():
        if 'backbone' in name:
            backbone_params.append(param)
        else:
            projection_head_params.append(param)
    
    # Initialize optimizer with different learning rates for backbone and head
    optimizer = torch.optim.Adam([
        {'params': backbone_params, 'lr': args.backbone_lr, 'weight_decay': args.weight_decay},
        {'params': projection_head_params, 'lr': args.learning_rate, 'weight_decay': args.proj_weight_decay}
    ])
    
    # Setup learning rate scheduler
    scheduler = WarmupCosineScheduler(
        optimizer, 
        warmup_epochs=15, 
        total_epochs=args.epochs,
        min_lr=5e-7
    )

    print("Initializing prototypes before training...")
    proto_init_start = time.time()
    initialize_prototypes(model, criterion, train_loader, args)
    proto_init_end = time.time()
    proto_init_time = proto_init_end - proto_init_start
    print(f"Prototype initialization completed in {proto_init_time:.2f} seconds")

    save_folder = save_path()
    
    # Main training loop
    for epoch in range(1, args.epochs + 1):      
        # Dynamic prototype update frequency
        if epoch <= 10:  
            current_proto_update_freq = 1  
        elif epoch <= 20:
            current_proto_update_freq = 2
        elif epoch <= 30:
            current_proto_update_freq = 3
        else:
            current_proto_update_freq = 4  

        scheduler.step(epoch)
        
        # Train for one epoch
        time1 = time.time()
        train_loss = train(train_loader, model, criterion, optimizer, epoch, args)
        
        # Update prototypes at specified frequency
        if epoch % current_proto_update_freq == 0:
            print(f"Epoch {epoch}: Updating prototypes (current freq: {current_proto_update_freq})")
            proto_update_start = time.time()
            initialize_prototypes(model, criterion, train_loader, args)
            proto_update_end = time.time()
            proto_update_time = proto_update_end - proto_update_start
            print(f"Prototype update at epoch {epoch} completed in {proto_update_time:.2f} seconds")
        
        time2 = time.time()
        
        # Get current learning rates
        lr_backbone = optimizer.param_groups[0]['lr']
        lr_projhead = optimizer.param_groups[1]['lr']
        
        print('Epoch {}, Time {:.2f}, Train Loss {:.3f}, '
              'LR_backbone {:.6f}, LR_projhead {:.6f}, Proto_Freq {}'.format(
                epoch, time2 - time1, train_loss,
                lr_backbone, lr_projhead, current_proto_update_freq))

        # Save model
        if epoch == 30 or epoch == 35 or epoch == 40 or epoch == 45 or epoch == 50:
            save_file = os.path.join(save_folder, f'PGCL_epoch_{epoch}.pth')
            state = {
                'model': model.state_dict(),
                'epoch': epoch,
                'criterion': criterion.state_dict(),
            }
            torch.save(state, save_file)
            print(f"Model saved at epoch {epoch}: {save_file}")

if __name__ == '__main__':
    main()