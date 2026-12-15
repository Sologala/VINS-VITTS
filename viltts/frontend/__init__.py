"""Vision frontend: MuJoCo stereo rendering + FAST/KLT/RANSAC feature tracking
+ target segmentation (MuJoCo segmentation rendering or rembg/u2net).

Produces estimator-ready Datasets (see run_frontend.py). The estimator is
unchanged; the frontend only replaces the synthetic feature projections with
features extracted from rendered images.
"""
