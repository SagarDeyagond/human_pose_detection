# models/

This directory holds the OpenPose Caffe model files.

- `*.prototxt` — network definitions (committed to git).
- `*.caffemodel` — trained weights (~200 MB each, **git-ignored**).

Download the weights with:

```bash
python scripts/download_models.py
```

See [../docs/models.md](../docs/models.md) for full details and keypoint maps.
