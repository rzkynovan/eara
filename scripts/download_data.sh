#!/usr/bin/env bash
# Downloads the three datasets into data/ in the layout src/data.py expects.
#   data/cifar-10-batches-py/                                   CIFAR-10 (Krizhevsky, 2009)
#   data/chmnist/Kather_texture_2016_image_tiles_5000/          Kather et al. (2016), Zenodo 53169, CC BY 4.0
#   data/lfw/lfw_home/                                          LFW (Huang et al., 2007), via scikit-learn
# Usage: bash scripts/download_data.sh   (from the repository root, with the Python env active)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/chmnist data/lfw

echo "== CIFAR-10"
python -c "import torchvision; torchvision.datasets.CIFAR10('data', train=True, download=True); torchvision.datasets.CIFAR10('data', train=False, download=True)"

echo "== CH-MNIST (Kather 2016, 5000 tiles)"
if [ ! -d data/chmnist/Kather_texture_2016_image_tiles_5000 ]; then
  curl -L --fail -o data/chmnist/kather5000.zip \
    https://zenodo.org/records/53169/files/Kather_texture_2016_image_tiles_5000.zip
  echo "936d0b95ae0f04f1f7b18a2b7e8c55776c3e887d102f645bcee752d1a6626a32  data/chmnist/kather5000.zip" | shasum -a 256 -c -
  unzip -q data/chmnist/kather5000.zip -d data/chmnist
fi

echo "== LFW (people with >= 20 images)"
python -c "from sklearn.datasets import fetch_lfw_people; fetch_lfw_people(data_home='data/lfw', min_faces_per_person=20, color=True, resize=0.5, download_if_missing=True)"

echo "Done. The first run builds tensor caches in data/cache/."
