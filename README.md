# Machine-Learning-Project
## Part B: Flowers Dataset
Download from Kaggle:
https://www.kaggle.com/datasets/alxmamaev/flowers-recognition

After downloading, place the folder in `data/part_b_flowers/`
and set `DATA_DIR` in the notebook to that path.

## Dataset

The SANAD dataset is not included in this repository because of its size.
Download it from [Kaggle](https://www.kaggle.com/datasets/haithemhermessi/sanad-dataset)
and extract the category folders under `data/part_c_sanad/`.

The notebooks expect this structure:

```text
data/
└── part_c_sanad/
    ├── Culture/
    ├── Finance/
    ├── Medical/
    ├── Politics/
    ├── Religion/
    ├── Sports/
    └── Tech/
```

Each category folder should contain its `.txt` articles. The `data/` directory
is ignored by Git and must be downloaded separately.
