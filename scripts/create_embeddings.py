import os
import torch
import numpy as np

from pathlib import Path
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from facenet_pytorch import MTCNN, InceptionResnetV1


device = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_PATH = Path("../data/img_align_celeba/")
EMBEDDINGS_PATH = Path("../data/embeddings/")
CROPPED_FACES_PATH = Path("../data/cropped_faces/")

BATCH_SIZE = 64
NUM_WORKERS = min(8, os.cpu_count() or 1)   # parallel JPEG decoding
MARGIN = 0.2
SAVE_CROPS = True


class ImageDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        return path, Image.open(path).convert("RGB")


def collate(batch):
    paths, imgs = zip(*batch)
    return list(paths), list(imgs)


def crop_with_margin(img, box, margin=MARGIN):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1 = max(0, x1 - margin * w)
    y1 = max(0, y1 - margin * h)
    x2 = min(img.width, x2 + margin * w)
    y2 = min(img.height, y2 + margin * h)
    return img.crop((int(x1), int(y1), int(x2), int(y2)))


@torch.inference_mode()
def main():
    EMBEDDINGS_PATH.mkdir(parents=True, exist_ok=True)
    if SAVE_CROPS:
        CROPPED_FACES_PATH.mkdir(parents=True, exist_ok=True)

    mtcnn = MTCNN(keep_all=True, device=device)
    resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    paths = sorted(p for p in IMAGE_PATH.iterdir()
                   if p.suffix.lower() in {".jpg", ".png"})

    loader = DataLoader(
        ImageDataset(paths),
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        collate_fn=collate,
        pin_memory=(device == "cuda"),
    )

    for batch_paths, batch_imgs in tqdm(loader):
        face_tensors, owners = [], []  # owners[n] = (image index in batch, face index)

        for j, img in enumerate(batch_imgs):
            boxes, _ = mtcnn.detect(img)
            if boxes is None:
                continue
            # extract() crops/aligns the given boxes without re-running detection
            faces = mtcnn.extract(img, boxes, save_path=None)
            face_tensors.append(faces)

            for k, box in enumerate(boxes):
                owners.append((j, k))
                if SAVE_CROPS:
                    crop = crop_with_margin(img, box)
                    crop.save(CROPPED_FACES_PATH / f"{batch_paths[j].stem}_face{k}.jpg")

        if not face_tensors:
            continue

        # One ResNet forward pass for all faces in the batch
        x = torch.cat(face_tensors).to(device, non_blocking=True)
        with torch.autocast(device_type=device, enabled=(device == "cuda")):
            emb = resnet(x)
        emb = torch.nn.functional.normalize(emb.float(), dim=1).cpu().numpy()

        for (j, k), e in zip(owners, emb):
            np.save(EMBEDDINGS_PATH / f"{batch_paths[j].stem}_{k}_embedding.npy", e)


if __name__ == "__main__":
    main()