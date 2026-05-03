## Repository layout

```
FinalProject/
├── colab/
│   ├── train_colab.ipynb         # end-to-end training
│   └── eda.ipynb                 # exploratory analysis of the chip pool
├── data/                         # generated locally — populated by data_prep/
│   ├── naip/                     # downloaded NAIP rasters
│   ├── footprints/               # downloaded building polygons
│   └── chips/                    # 1024x1024 PNG chips
├── data_prep/
│   ├── aois.py                   # 12 curated Montana AOI bboxes
│   ├── download_footprints.py    # puts ms-buildings in data/footprints/
│   ├── download_naip.py          # puts NAIP in data/naip/
│   ├── download_multi.py         # batch driver: download all AOIs
│   ├── make_tiles.py             # rasterize + chip: goes to data/chips/
│   └── make_eda_pool.py          # build the EDA candidate pool
├── frontend/
│   ├── app.py                    # streamlit demo
│   └── requirements.txt          # frontend-only dependencies
├── misc/
│   ├── infer_single.py           # run a model on one chip from disk
│   └── eval_compare.py           # runs metrics to compare 3/4/6 channel models
├── report_materials/
│   ├── main.tex                  # main report
│   ├── references.bib            # bibliography for main report
│   ├── main.pdf                  # compiled report
│   └── figures/                  # report figures
├── RSAM-Seg-main/                # code from RSAM-Seg paper
│   └── ...
├── trained_models/               # holds .pth 's for each model
│   └── ...
├── requirements.txt
└── README.md
```

### Steps to replicate demo (for Linux)

```bash
unzip FinalProject.zip
cd FinalProject
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```bash
streamlit run frontend/app.py
```

Once on the localhosted Streamlit webapp:
1. Select a model from the sidebar.
2. Pick a random point inside Montana.
3. Run the selected model on the chip to view the predicted mask.

To train on your own: 
Open `colab/train_colab.ipynb` in Google Colab, set the runtime to a T4 GPU, and
run all cells. Create a zip including all code modules as structured in the repository,
which the notebook will prompt you to upload.