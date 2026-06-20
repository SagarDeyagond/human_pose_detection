# Models

This project uses the pre-trained **OpenPose** body-pose Caffe models from the
CMU Perceptual Computing Lab, executed via OpenCV's DNN module.

## Files

Each model has two files, both expected in the `models/` directory:

| Model | Prototxt (committed)                              | Weights (downloaded)            | Keypoints |
|-------|--------------------------------------------------|---------------------------------|-----------|
| COCO  | `pose_deploy_linevec.prototxt`                   | `pose_iter_440000.caffemodel`   | 18        |
| MPI   | `pose_deploy_linevec_faster_4_stages.prototxt`   | `pose_iter_160000.caffemodel`   | 15        |

- The `.prototxt` files describe the network and are small, so they are kept in
  the repository.
- The `.caffemodel` weight files are ~200 MB each and are **git-ignored**.

## Downloading the weights

```bash
python scripts/download_models.py          # both models
python scripts/download_models.py --model coco
```

The script downloads from the official CMU mirror:

```
http://posefs1.perception.cs.cmu.edu/OpenPose/models/pose/coco/pose_iter_440000.caffemodel
http://posefs1.perception.cs.cmu.edu/OpenPose/models/pose/mpi/pose_iter_160000.caffemodel
```

If those URLs are unavailable, the same weights are mirrored in the official
[OpenPose repository](https://github.com/CMU-Perceptual-Computing-Lab/openpose)
under `models/pose/`.

## Keypoint reference

### COCO (18 points)

```
0  Nose       6  LElbow     12 LKnee
1  Neck       7  LWrist     13 LAnkle
2  RShoulder  8  RHip       14 REye
3  RElbow     9  RKnee      15 LEye
4  RWrist     10 RAnkle     16 REar
5  LShoulder  11 LHip       17 LEar
```

### MPI (15 points)

```
0  Head       5  LShoulder  10 RAnkle
1  Neck       6  LElbow     11 LHip
2  RShoulder  7  LWrist     12 LKnee
3  RElbow     8  RHip       13 LAnkle
4  RWrist     9  RKnee      14 Chest
```

## Choosing a model

- **COCO** is more accurate and detects the eyes/ears; use it when quality
  matters most.
- **MPI** (the faster 4-stage network) trades a little accuracy for speed; use
  it for near-real-time / webcam scenarios.

## Note on the COCO prototxt

The committed `pose_deploy_linevec.prototxt` had its 12 final output layers
(`conv5_5_CPM_L1/L2` and `Mconv7_stage2..6_L1/L2`) declared with the wrong
`num_output` values (`28`/`16`, the MPI dimensions) while the COCO weights are
`38` PAF channels and `19` heatmap channels. This caused a reshape error in
OpenCV's DNN module. The prototxt has been corrected to `38`/`19` so the COCO
model loads and runs correctly. If you replace it with a fresh copy, apply the
same correction.

## License

The OpenPose models are licensed for **non-commercial / research use** by CMU.
Review the [OpenPose license](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/LICENSE)
before any commercial use.
