"""Predictor order and class labels from Breast Cancer Wisconsin (Original)."""

FIELDS = [
    {"name": "clump_thickness", "label": "Clump thickness"},
    {"name": "uniformity_cell_size", "label": "Uniformity of cell size"},
    {"name": "uniformity_cell_shape", "label": "Uniformity of cell shape"},
    {"name": "marginal_adhesion", "label": "Marginal adhesion"},
    {"name": "single_epithelial_cell_size", "label": "Single epithelial cell size"},
    {"name": "bare_nuclei", "label": "Bare nuclei"},
    {"name": "bland_chromatin", "label": "Bland chromatin"},
    {"name": "normal_nucleoli", "label": "Normal nucleoli"},
    {"name": "mitoses", "label": "Mitoses"},
]
FEATURES = [field["name"] for field in FIELDS]
CLASS_LABELS = {0: "Benign (2)", 1: "Malignant (4)"}
