import os
import torch
import torchvision
from dataset import CityscapesDataset
from torch.utils.data import DataLoader
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from cityscapesscripts.helpers.labels import id2label
from cityscapesscripts.helpers.labels import trainId2label
from torchvision.transforms.functional import to_pil_image
from tqdm import tqdm
import seaborn as sns


def train_fn(loader, model, device, optimizer, loss_fn, scaler):
    model.train()
    loop = tqdm(loader)
    for batch_idx, (data, targets) in enumerate(loop):
        data = data.to(device)
        targets = targets.to(device)

        if targets.ndim == 4 and targets.shape[1] == 1:
            targets = targets.squeeze(1)

        with torch.cuda.amp.autocast(enabled=(device == 'cuda')):
            predictions = model(data)
            loss = loss_fn(predictions, targets)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        loop.set_postfix(loss=loss.item())


def save_checkpoint(state, filename="my_checkpoint.pth.tar"):
    print("=> Saving checkpoint")
    torch.save(state, filename)


def load_checkpoint(checkpoint, model, optimizer):
    print("=> Loading checkpoint")
    model.load_state_dict(checkpoint["state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer"])


def get_loaders(train_dir, train_maskdir, val_dir, val_maskdir, batch_size, train_transform, val_transform, num_workers=4, pin_memory=True, test=False, test_size=0.1, test_val_size=0.1):
    train_ds = CityscapesDataset(train_dir, train_maskdir, transform=train_transform)
    val_ds = CityscapesDataset(val_dir, val_maskdir, transform=val_transform)

    print(f"Train dataset size: {len(train_ds)}")
    print(f"Validation dataset size: {len(val_ds)}")

    if test:
        n_train = len(train_ds)
        n_val = len(val_ds)
        train_end_index = int(n_train * test_size)
        val_end_index = int(n_val * test_val_size)

        train_indices = torch.randperm(n_train).tolist()
        val_indices = torch.randperm(n_val).tolist()

        train_ds = torch.utils.data.Subset(train_ds, train_indices[:train_end_index])
        val_ds = torch.utils.data.Subset(val_ds, val_indices[:val_end_index])

        print(f"Train dataset size after split: {len(train_ds)}")
        print(f"Validation dataset size after split: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, shuffle=False)

    return train_loader, val_loader


def show_sample(images, masks, num_samples=2, mean=None, std=None):
    figure, ax = plt.subplots(nrows=num_samples, ncols=2, figsize=(10, 5 * num_samples))
    
    if mean is not None and std is not None:
        # Ensure mean and std are tensors with correct shape
        mean = torch.tensor(mean).view(1, 3, 1, 1).to(images.device)
        std = torch.tensor(std).view(1, 3, 1, 1).to(images.device)

    for i in range(num_samples):
        image = images[i]
        mask = masks[i].squeeze()  
        
        if mean is not None and std is not None:
            image = (image * std + mean).clamp(0, 1)
        
        if image.dim() == 4:
            image = image.squeeze(0)

        image = image.permute(1, 2, 0).cpu().numpy()
        mask = mask.cpu().numpy() 

        ax[i, 0].imshow(image)
        ax[i, 0].set_title("Training Image")
        ax[i, 0].axis('off')

        ax[i, 1].imshow(mask, cmap='gray', interpolation="nearest")
        ax[i, 1].set_title("Training Mask")
        ax[i, 1].axis('off')

    plt.tight_layout()
    plt.show()


def calculate_metrics(loader, model, device):
    num_classes = len(id2label) - 1
    confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    model.eval()
    with torch.no_grad():
        for images, true_masks in loader:
            images = images.to(device)
            true_masks = true_masks.to(device).squeeze(1)
            preds = model(images).argmax(1)  # [N, H, W]

            preds = preds.view(-1)
            true_masks = true_masks.view(-1)

            mask = (true_masks >= 0) & (true_masks < num_classes)
            preds, true_masks = preds[mask], true_masks[mask]
            np.add.at(confusion_matrix, (true_masks.cpu().numpy(), preds.cpu().numpy()), 1)

    true_positive = np.diag(confusion_matrix)
    false_positive = confusion_matrix.sum(axis=0) - true_positive
    false_negative = confusion_matrix.sum(axis=1) - true_positive

    per_class_accuracy = true_positive / (true_positive + false_positive + false_negative + 1e-6)

    precision = true_positive / (true_positive + false_positive + 1e-6)
    recall = true_positive / (true_positive + false_negative + 1e-6)

    f1_score = 2 * (precision * recall) / (precision + recall + 1e-6)

    micro_precision = true_positive.sum() / (true_positive.sum() + false_positive.sum() + 1e-6)
    micro_recall = true_positive.sum() / (true_positive.sum() + false_negative.sum() + 1e-6)
    micro_f1 = 2 * (micro_precision * micro_recall) / (micro_precision + micro_recall + 1e-6)

    macro_f1 = f1_score.mean()

    dice_coeff = f1_score

    accuracy = true_positive.sum() / (confusion_matrix.sum() + 1e-6) * 100

    metrics = {
        "Confusion Matrix": confusion_matrix,
        "Precision": {id2label[i].name: precision[i] for i in range(num_classes) if i in id2label},
        "Recall": {id2label[i].name: recall[i] for i in range(num_classes) if i in id2label},
        "F1 Score": {id2label[i].name: f1_score[i] for i in range(num_classes) if i in id2label},
        "Per-Class Accuracy": {id2label[i].name: per_class_accuracy[i] for i in range(num_classes) if i in id2label},
        "Dice Coefficient": {id2label[i].name: dice_coeff[i] for i in range(num_classes) if i in id2label},
        "Overall Metrics": {
            "Accuracy": accuracy,
            "Micro F1 Score": np.mean(f1_score),
            "Macro F1 Score": f1_score.mean()

        }
    }

    model.train()

    return metrics


def display_metrics(metrics, display_confusion_matrix=True):

    if display_confusion_matrix:
        plot_confusion_matrix(metrics['Confusion Matrix'])
    print("Per-Class Metrics:")
    for k, v in metrics.items():
        if k != "Overall Metrics" and k != "Confusion Matrix":
            print(f"\n{k}:")
            if isinstance(v, dict):
                for class_name, class_value in v.items():
                    print(f"  {class_name}: {class_value:.4f}")
            else:
                print(v)
        elif k == "Overall Metrics":
            print("\nOverall Metrics:")
            for metric_name, metric_value in metrics["Overall Metrics"].items():
                print(f"  {metric_name}: {metric_value:.4f}")



def prepare_labels():
    return [id2label[i].name for i in range(len(id2label)-1)]


def plot_confusion_matrix(cm, labels=prepare_labels(), title='Confusion Matrix'):
    plt.figure(figsize=(14, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title(title)
    plt.show()


def convert_trainId_to_id(pred):
    pred_id = np.copy(pred)
    for train_id, label in trainId2label.items():
        pred_id[pred == train_id] = label.id
    return pred_id



def label_to_color_image(label):
    # Initialize an RGB image with the same dimensions as the label image
    colored_label = np.zeros((label.shape[0], label.shape[1], 3), dtype=np.uint8)
    
    # Map each trainId to its corresponding color
    for train_id, label_info in trainId2label.items():
        mask = (label == train_id)
        colored_label[mask] = label_info.color
    
    return colored_label


def get_confidence_scores(prediction, confidence):
    unique_classes = np.unique(prediction)
    confidence_scores = {}
    for class_id in unique_classes:
        class_confidence = confidence[prediction == class_id].mean()
        confidence_scores[class_id] = class_confidence
    return confidence_scores


def visualize_and_save(images, masks, predictions, confidences, epoch, batch_idx, idx, save, save_path, original_size, target_size):
    for image, mask, prediction, confidence in zip(images, masks, predictions, confidences):
        # Adjust this part to maintain aspect ratio
        resize_ratio = min(target_size[0] / original_size[0], target_size[1] / original_size[1])
        new_size = (int(original_size[0] * resize_ratio), int(original_size[1] * resize_ratio))

        # Handle tensor images for visualization
        if torch.is_tensor(image):
            if image.dim() == 4:
                image = image.squeeze(0)  # Remove batch dimension if present
            image = to_pil_image(image.cpu())  # Convert to PIL after removing batch dimension

        if torch.is_tensor(mask):
            if mask.dim() == 4:
                mask = mask.squeeze(0)
            mask = to_pil_image(mask.cpu())

        # Resize images and masks for consistent display
        image = image.resize(new_size)
        mask = mask.resize(new_size)

        # Convert prediction to color image
        prediction_image = Image.fromarray(label_to_color_image(prediction)).resize(new_size)

        plt.figure(figsize=(20, 10))
        plt.subplot(1, 3, 1)
        plt.imshow(image)
        plt.title('Original Image')
        plt.axis('off')

        plt.subplot(1, 3, 2)
        plt.imshow(mask)
        plt.title('True Mask')
        plt.axis('off')

        plt.subplot(1, 3, 3)
        plt.imshow(prediction_image)
        plt.title('Predicted Mask')
        plt.axis('off')

        if save:
            plt.savefig(f'{save_path}/image_{epoch}_{batch_idx}_{idx}.png')
        plt.show()




def load_images_and_masks_from_directory(device, directory, limit, image_transform, target_size):
    image_list = os.listdir(directory)
    images = []
    masks = []

    for i, image_name in enumerate(image_list):

        if limit > 0 and i >= limit:
            break

        image_path = os.path.join(directory, image_name)
        mask_path = image_path.replace('images', 'masks').replace('leftImg8bit', 'gtFine_labelIds')

        image = Image.open(image_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')

        image = image.resize(target_size)
        mask = mask.resize(target_size, resample=Image.NEAREST)

        if image_transform:
            image_dict = image_transform(image=np.array(image))
            image = image_dict['image'].unsqueeze(0).to(device)

        images.append(image)
        masks.append(mask)

    return images, masks


def load_images_and_masks_from_loader(loader):
    images = []
    masks = []

    for images_batch, masks_batch in loader:
        for image, mask in zip(images_batch, masks_batch):
            images.append(image)
            masks.append(mask)

    return images, masks


def predict(model, device, image_source, image_transform, save, save_path, target_size, epoch, limit=10):
    model.eval()
    images, masks = load_images_and_masks_from_directory(device, image_source, limit, image_transform, target_size)
    for idx, (image, mask) in enumerate(zip(images, masks)):
        output = model(image.to(device))
        predictions = torch.argmax(output.squeeze(), dim=0).detach().cpu().numpy()
        confidences = torch.nn.functional.softmax(output, dim=1).max(dim=1)[0].detach().cpu().numpy()
        
        visualize_and_save([image], [mask], [predictions], [confidences], epoch, 0, idx, save, save_path, target_size)

    model.train()