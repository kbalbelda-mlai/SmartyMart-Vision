# Synthetic Dataset Generator

This module builds temporary YOLO-format training datasets from active item records and transparent PNG reference images.

The generator reads active items from the database, samples backgrounds, places item references onto a fixed-size canvas, creates YOLO bounding-box labels, and writes summary artifacts for review.

Heavy synthetic images are treated as runtime artifacts and should not be committed to Git.
