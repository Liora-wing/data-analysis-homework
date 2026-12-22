import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import sklearn
import torch
import torchvision
import transformers
from PIL import Image
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import Compose, Normalize, Resize, ToTensor
from transformers import Dinov2Model


CLASSES = np.arange(10)
SEED = 42
TARGET = 0.50
DINO_REVISION = 'ed25f3a31f01632728cabb09d1542f84ab7b0056'
VERSIONS = (
    ('V0', 'Majority class', 'pixels', None),
    ('V1', 'RGB pixels + logistic regression', 'pixels', None),
    ('V2', 'Frozen ResNet-18 + logistic regression', 'resnet', None),
    ('V3', 'V2 + inverse-square-root frequency weights', 'resnet', 0.5),
    ('V4', 'V3 + horizontal-flip feature averaging', 'flip', 0.5),
    ('V5', 'V4 with a frozen DINOv2-S/14 encoder', 'dinov2', 0.5),
)


def csv_rows(archive, name, expected_fields):
    reader = csv.DictReader(io.StringIO(archive.read(name).decode('utf-8-sig')))
    if reader.fieldnames != expected_fields:
        raise ValueError(f'Unexpected header in {name}: {reader.fieldnames}')
    return list(reader)


def read_images(archive, folder, rows):
    names = [f"{folder}/{row['image_id']}.png" for row in rows]
    files = [name for name in archive.namelist() if name.startswith(f'{folder}/')
             and name.endswith('.png')]
    if len(names) != 378 or len(set(names)) != len(names) or sorted(files) != sorted(names):
        raise ValueError(f'{folder} images do not match the CSV rows')
    images = []
    for name in names:
        with Image.open(io.BytesIO(archive.read(name))) as image:
            if image.mode != 'RGB' or image.size != (32, 32):
                raise ValueError(f'Expected a 32 x 32 RGB image: {name}')
            images.append(image.copy())
    return images


def pretrained_encoder(device):
    transform = Compose([
        Resize((224, 224)), ToTensor(),
        Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    return model.to(device).eval(), transform


class DinoEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Dinov2Model.from_pretrained('facebook/dinov2-small',
                                                    revision=DINO_REVISION,
                                                    use_safetensors=True)

    def forward(self, batch):
        return self.backbone(pixel_values=batch).last_hidden_state[:, 0]


@torch.inference_mode()
def embeddings(images, model, transform, device, include_flip):
    original = []
    averaged = []
    for offset in range(0, len(images), 32):
        batch = torch.stack([transform(image) for image in images[offset:offset + 32]])
        batch = batch.to(device)
        normal_features = model(batch)
        original.append(normal_features.cpu().numpy())
        if include_flip:
            averaged.append(((normal_features + model(batch.flip(-1))) / 2).cpu().numpy())
    result = {'resnet': normalize(np.concatenate(original))}
    if include_flip:
        result['flip'] = normalize(np.concatenate(averaged))
    return result


def pixel_features(images):
    return np.stack([
        np.asarray(image.resize((8, 8), Image.Resampling.BOX), dtype=np.float32).ravel() / 255
        for image in images
    ])


def fit_classifier(version, features, labels):
    version_id, _, _, exponent = version
    if version_id == 'V0':
        return DummyClassifier(strategy='most_frequent').fit(features, labels)
    class_weight = None
    if exponent is not None:
        counts = np.bincount(labels, minlength=len(CLASSES))
        weights = counts.astype(float) ** -exponent
        weights /= np.average(weights, weights=counts)
        class_weight = dict(zip(CLASSES, weights))
    return LogisticRegression(C=10, max_iter=2000, class_weight=class_weight).fit(features, labels)


def scores(labels, predictions):
    return {
        'macro_f1': f1_score(labels, predictions, average='macro', labels=CLASSES, zero_division=0),
        'balanced_accuracy': recall_score(labels, predictions, average='macro', labels=CLASSES,
                                          zero_division=0),
        'accuracy': accuracy_score(labels, predictions),
    }


def evaluate(version, features, labels, splits):
    predictions = np.full(labels.shape, -1)
    fold_scores = []
    for training, validation in splits:
        classifier = fit_classifier(version, features[training], labels[training])
        predictions[validation] = classifier.predict(features[validation])
        fold_scores.append(scores(labels[validation], predictions[validation]))
    if (predictions < 0).any():
        raise RuntimeError('Missing validation predictions')
    return {
        'id': version[0], 'description': version[1],
        **scores(labels, predictions), 'fold_scores': fold_scores,
        'per_class_f1': f1_score(labels, predictions, average=None, labels=CLASSES,
                                 zero_division=0).tolist(),
        'per_class_recall': recall_score(labels, predictions, average=None, labels=CLASSES,
                                         zero_division=0).tolist(),
        'confusion_matrix': confusion_matrix(labels, predictions, labels=CLASSES).tolist(),
    }, predictions


def write_csv(path, header, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def run(dataset, output, device):
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new or empty output directory so older results cannot be confused.')
    torch.set_num_threads(4)
    with ZipFile(dataset) as archive:
        training_rows = csv_rows(archive, 'train.csv', ['image_id', 'label'])
        class_rows = csv_rows(archive, 'classes.csv', ['label', 'class'])
        class_names = {int(row['label']): row['class'] for row in class_rows}
        labels = np.array([int(row['label']) for row in training_rows])
        if sorted(class_names) != CLASSES.tolist() or np.unique(labels).tolist() != CLASSES.tolist():
            raise ValueError('Expected labels 0 through 9')
        training_images = read_images(archive, 'train', training_rows)
        image_hashes = {hashlib.sha256(image.tobytes()).digest() for image in training_images}
        if len(image_hashes) != len(training_images):
            raise ValueError('Duplicate training images require grouped splitting')

        model, transform = pretrained_encoder(device)
        print(f'Extracting training features on {device}...', flush=True)
        feature_sets = embeddings(training_images, model, transform, device, include_flip=True)
        print('Extracting frozen DINOv2-S/14 features...', flush=True)
        dino = DinoEncoder().to(device).eval()
        feature_sets['dinov2'] = embeddings(training_images, dino, transform, device,
                                             include_flip=True)['flip']
        feature_sets['pixels'] = pixel_features(training_images)
        splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
                      .split(np.zeros(len(labels)), labels))
        fold_ids = np.empty(len(labels), dtype=int)
        for fold_id, (_, validation) in enumerate(splits, 1):
            fold_ids[validation] = fold_id

        results = []
        all_predictions = []
        for version in VERSIONS:
            result, predictions = evaluate(version, feature_sets[version[2]], labels, splits)
            results.append(result)
            all_predictions.append(predictions)
            print(f"{version[0]} Macro-F1={result['macro_f1']:.2%}, "
                  f"balanced accuracy={result['balanced_accuracy']:.2%}", flush=True)
        eligible = [item for item in results if min(item['macro_f1'], item['balanced_accuracy'])
                    >= TARGET]
        if not eligible:
            raise SystemExit('No model met both 50% validation targets; no deliverables written.')
        best = max(eligible, key=lambda item: item['macro_f1'])
        selected = next(version for version in VERSIONS if version[0] == best['id'])
        feature_type = selected[2]

        test_rows = csv_rows(archive, 'sample_submission.csv', ['image_id', 'label'])
        test_images = read_images(archive, 'test', test_rows)
        test_hashes = {hashlib.sha256(image.tobytes()).digest() for image in test_images}
        if image_hashes & test_hashes:
            raise ValueError('Exact training/test image overlap detected')
        print('Refitting on all labeled rows and predicting template IDs...', flush=True)
        if feature_type == 'pixels':
            test_features = pixel_features(test_images)
        elif feature_type == 'dinov2':
            test_features = embeddings(test_images, dino, transform, device,
                                       include_flip=True)['flip']
        else:
            test_features = embeddings(test_images, model, transform, device,
                                       include_flip=feature_type == 'flip')[feature_type]
        classifier = fit_classifier(selected, feature_sets[feature_type], labels)
        predictions = classifier.predict(test_features)

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'submission.csv', ['image_id', 'label'],
              zip((row['image_id'] for row in test_rows), predictions))
    write_csv(output / 'validation_predictions.csv',
              ['image_id', 'label', 'fold', *(version[0] for version in VERSIONS)],
              zip((row['image_id'] for row in training_rows), labels, fold_ids, *all_predictions))
    summary = {
        'dataset_sha256': hashlib.sha256(dataset.read_bytes()).hexdigest(),
        'dinov2_revision': DINO_REVISION,
        'seed': SEED, 'folds': 5, 'target': TARGET, 'selected': best['id'], 'results': results,
        'classes': [class_names[label] for label in CLASSES],
        'train_counts': np.bincount(labels, minlength=len(CLASSES)).tolist(),
        'test_size': len(test_rows), 'test_prediction_counts': np.bincount(
            predictions, minlength=len(CLASSES)).tolist(),
        'environment': {'torch': torch.__version__, 'torchvision': torchvision.__version__,
                        'scikit-learn': sklearn.__version__, 'numpy': np.__version__,
                        'transformers': transformers.__version__, 'device': str(device)},
    }
    (output / 'metrics.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f"Selected {best['id']}; wrote {len(predictions)} predictions to {output}")


def main():
    parser = argparse.ArgumentParser(description='Long-tailed 10-class image classification')
    parser.add_argument('dataset', type=Path, help='Path to student_package.zip')
    parser.add_argument('--output', type=Path, default=Path('results'), help='New output folder')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    run(args.dataset, args.output, torch.device(args.device))


if __name__ == '__main__':
    main()
