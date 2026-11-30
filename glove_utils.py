"""
GloVe downloader, loader, and class-embedding utilities for DisGUIDE multimodal extension.
New file — does NOT touch any existing module.
"""

import os
import zipfile
import urllib.request
import time

# ---------------------------------------------------------------------------
# CIFAR-100 fine-class names in the same order as torchvision/the dataset
# (alphabetical, 100 entries). Used by build_class_embedding_matrix and
# sanity_check throughout the multimodal pipeline.
# ---------------------------------------------------------------------------
CIFAR100_CLASSES = [
    'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle',
    'bicycle', 'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel',
    'can', 'castle', 'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock',
    'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur',
    'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster',
    'house', 'kangaroo', 'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion',
    'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain', 'mouse',
    'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear',
    'pickup_truck', 'pine_tree', 'plain', 'plate', 'poppy', 'porcupine',
    'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket', 'rose', 'sea',
    'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake', 'spider',
    'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table', 'tank',
    'telephone', 'television', 'tiger', 'tractor', 'train', 'trout', 'tulip',
    'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman', 'worm',
]
assert len(CIFAR100_CLASSES) == 100, "CIFAR100_CLASSES must have exactly 100 entries"


# ---------------------------------------------------------------------------
# Download helpers (exact implementation provided in the task spec)
# ---------------------------------------------------------------------------

def download_glove(glove_dir="./data/glove"):
    glove_txt_path = os.path.join(glove_dir, "glove.6B.300d.txt")
    os.makedirs(glove_dir, exist_ok=True)
    if os.path.exists(glove_txt_path):
        print(f"Found cached GloVe at {glove_txt_path}")
        return glove_txt_path

    sources = [
        ("HF mirror 1", "https://huggingface.co/spaces/Vrk/SkimLit/resolve/main/glove.6B.300d.txt", False),
        ("HF mirror 2", "https://huggingface.co/Daniel-Saeedi/DoubleHardDebias/resolve/main/original/glove.6B.300d.txt", False),
        ("Stanford (zip, may be unreliable)", "https://nlp.stanford.edu/data/glove.6B.zip", True),
    ]

    def try_download(url, dest, max_retries=3, timeout=60):
        for attempt in range(1, max_retries + 1):
            try:
                print(f"  Attempt {attempt}/{max_retries}: {url}")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as f:
                    total = resp.getheader("Content-Length")
                    total = int(total) if total else None
                    downloaded = 0
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            print(f"\r    {downloaded/1e6:.0f}MB/{total/1e6:.0f}MB", end="")
                    print()
                return True
            except Exception as e:
                print(f"    Failed: {e}")
                if os.path.exists(dest):
                    os.remove(dest)
                if attempt < max_retries:
                    time.sleep(5)
        return False

    for label, url, is_zip in sources:
        print(f"Trying: {label}")
        if is_zip:
            zip_path = os.path.join(glove_dir, "glove.6B.zip")
            if try_download(url, zip_path):
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extract("glove.6B.300d.txt", glove_dir)
                return glove_txt_path
        else:
            if try_download(url, glove_txt_path):
                return glove_txt_path
    raise RuntimeError(f"All GloVe sources failed. Manually place the file at: {glove_txt_path}")


def load_glove_dict(path):
    """Load GloVe text file into a {word: [float, ...]} dict."""
    glove = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            glove[parts[0]] = [float(x) for x in parts[1:]]
    return glove


def build_class_embedding_matrix(class_names, glove_dict, glove_dim=300):
    """
    Build a [num_classes, glove_dim] float32 tensor of class embeddings.
    Multi-word class names (e.g. 'aquarium_fish') are averaged over found words.
    Zero vector used for OOV classes.
    """
    import torch
    vectors = []
    for name in class_names:
        words = name.replace("_", " ").split()
        found = [glove_dict[w] for w in words if w in glove_dict]
        vectors.append(torch.tensor(found, dtype=torch.float32).mean(dim=0)
                       if found else torch.zeros(glove_dim))
    return torch.stack(vectors)   # [num_classes, glove_dim] on CPU


def sanity_check(embedding_matrix, class_names, device="cpu"):
    """
    Verify that semantically related classes are closer than unrelated ones.
    dolphin <-> whale should be more similar than dolphin <-> telephone.
    Raises RuntimeError if the check fails (bad embeddings).
    """
    import torch
    import torch.nn.functional as F
    idx_a = class_names.index("dolphin")
    idx_b = class_names.index("whale")
    idx_c = class_names.index("telephone")
    sim_related = F.cosine_similarity(
        embedding_matrix[idx_a].unsqueeze(0),
        embedding_matrix[idx_b].unsqueeze(0)).item()
    sim_unrelated = F.cosine_similarity(
        embedding_matrix[idx_a].unsqueeze(0),
        embedding_matrix[idx_c].unsqueeze(0)).item()
    print(f"Sanity check: dolphin-whale similarity = {sim_related:.3f}, "
          f"dolphin-telephone = {sim_unrelated:.3f}")
    if sim_related <= sim_unrelated:
        raise RuntimeError(
            "SANITY CHECK FAILED: GloVe embeddings do not show expected semantic "
            "structure. STOP.")
    print("Sanity check PASSED.")

