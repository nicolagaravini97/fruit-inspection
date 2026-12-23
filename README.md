# Fruit Inspection with Computer Vision

Three university tasks on automated visual inspection of fruit, written in Python with OpenCV. They use classical image processing and statistical colour classification.

| Task | Goal | Main techniques |
|---|---|---|
| [1. Apple defects](apple-defect/) | Find, count and box surface defects | Otsu threshold, flood fill, Canny, morphology, blob labelling |
| [2. Russet detection](apple-color/) | Segment reddish-brown areas on apple skin | Median filter, Mahalanobis distance (RGB and HSV) |
| [3. Kiwi defects](kiwi-defect/) | Same as task 1, with a cluttered background | Largest-blob selection, Canny, morphology |

## Task 1: Apple defect detection

1. Build a foreground mask (Otsu threshold and flood fill), then erode it to ignore edge shadows.
2. Adjust intensity with an exponential operator and detect edges with Canny inside the mask.
3. Close and fill the edge regions.
4. Label them with a two-scan algorithm and draw each minimum enclosing rectangle.

![Detected apple defects](images/apple-defects.png)

## Task 2: Russet detection

Two approaches, both based on the Mahalanobis distance from a reference colour:

- **RGB** (`Task_2_RGB.py`): reference colours come from hand-picked regions, so it is faster but tied to specific images and apple colours.
- **HSV** (`Task_2_HSV.py`): the reference region is estimated automatically from each image's hue. It generalises better, but runs slower and shows more false positives near edges.

![Russet areas found by the HSV method](images/russet-hsv.png)

## Task 3: Kiwi inspection

The background contains stickers and dirt, so the largest foreground blob is selected as the kiwi before looking for defects. A small morphological opening suppresses the edge caused by the stem.

![Kiwi inspection results](images/kiwi-defects.png)

## Repository structure

```
├── apple-defect/   # task 1
├── apple-color/    # task 2
├── kiwi-defect/    # task 3
└── images/         # figures used in this README
```

Each task folder contains `scripts/` (code), `media/` (input images) and `docs/` (full report).

## Getting started

The code uses the OpenCV 3 API and `np.int0`, so it needs OpenCV 3.x and NumPy below 2. Tested with Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install "opencv-python==3.4.18.65" "numpy<2" matplotlib
```

The scripts load images from the current directory, so run them from each task's `media/` folder:

```bash
cd apple-defect/media
python ../scripts/First_task.py

cd ../../apple-color/media
python ../scripts/Task_2_RGB.py
python ../scripts/Task_2_HSV.py

cd ../../kiwi-defect/media
python ../scripts/Final.py
```

Figures open one at a time; close each window to continue.
