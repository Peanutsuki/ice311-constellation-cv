ICE 311 - DIGITAL IMAGE PROCESSING: CONSTELLATION RECOGNITION SYSTEM
Standalone Application & Source Code Guide

1. FOLDER CONTENTS
   - app.py            : Standalone Gradio Web Application (4-Stage Image-Adaptive
                         DIP Pipeline + YOLOv8s Inference + Star-Centroid Skeleton)
   - best.pt           : Custom-trained YOLOv8s_DIP_v3_General model weights
   - requirements.txt  : Required Python dependencies

2. HOW TO RUN LOCALLY (Windows / macOS / Linux, Python 3.10+)
   Step 1: Open a terminal inside this folder (07_Standalone_Application).
   Step 2: Install dependencies:
           pip install -r requirements.txt
   Step 3: Launch the web interface:
           python app.py
   Step 4: Open the local URL printed in the terminal (e.g., http://127.0.0.1:7860)
           in your browser, upload a night-sky image, and click "Analyze Sky Image".

3. HOW TO RUN IN GOOGLE COLAB
   Open Notebook 04 (ICE311_ConstellationCV_04_Web_App.ipynb) with Google Drive
   mounted and run all cells to launch the inline Gradio interface.
