# Knee MRI Atlas

An interactive Streamlit dashboard that visualizes 12 predicted knee findings on a 3D schematic knee.

> **Disclaimer:** This demo uses synthetic data (random noise images). The scores have no medical meaning and must not be used for diagnosis.

## Features

- **3D Knee Map:** rotate the knee and pick a finding to see its score and agreement across 3 model folds
- **MRI Cube:** explore sagittal, coronal, and axial slices in 3D
- **Ranking:** sunburst and lollipop charts, with CSV download

## Findings

ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA, Lateral OA, PF OA, Effusion, Synovitis, Baker's Cyst, Contusion, Fracture

## How It Works

1. DICOM series are preprocessed into standardized volumes
2. Three pretrained 2.5D ConvNeXt-Tiny checkpoints run inference in Jupyter Notebook
3. The predictions are averaged and saved to `knee_results.npz`
4. The Streamlit app loads this file and renders the dashboard

## Run Locally

    pip install -r requirements.txt
    streamlit run app.py

## Credits

The model weights, model code, and preprocessing code come from the Kaggle dataset **RSNA Knee 2.5D ConvNeXt reader** by its original author. I did not train the model. My work covers running inference and building the dashboard.

## Limitations

- Marker positions on the 3D knee are illustrative; the model does not localize findings
- The pipeline has not been evaluated on real MRI data in this project
