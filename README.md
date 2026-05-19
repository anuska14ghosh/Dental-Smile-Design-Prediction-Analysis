This project develops a preliminary AI-assisted Digital Smile Design workflow using computer vision techniques. The pipeline uses facial landmark detection through MediaPipe and image processing with OpenCV to analyze smile morphology, detect lip structures, crop the mouth region, estimate smile curvature, and segment visible teeth from a facial image.

The workflow is divided into five modular stages:

Image Loading
Facial Landmark Detection
Mouth ROI Extraction
Smile Arc Analysis
Tooth Segmentation

It takes facial and dental measurements of a patient and predicts:

Recommended smile style
Veneer width
Incisal display
Confidence score for the smile style

The system is designed as a clinical decision-support ML model for dentists.
