[](https://huggingface.co/Pointcept/PointTransformerV3#model-zoo)
Model Zoo
---------------------------------------------------------------------------

### [](https://huggingface.co/Pointcept/PointTransformerV3#1-indoor-semantic-segmentation)
1\. Indoor semantic segmentation

| Model | Benchmark | Additional Data | Num GPUs | Val mIoU | Config | Tensorboard | Exp Record |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PTv3 | ScanNet | ✗   | 4   | 77.6% | [link](https://github.com/Pointcept/Pointcept/blob/main/configs/scannet/semseg-pt-v3m1-0-base.py) | [link](https://huggingface.co/Pointcept/PointTransformerV3/tensorboard) | [link](https://huggingface.co/Pointcept/PointTransformerV3/tree/main/scannet-semseg-pt-v3m1-0-base) |
| PTv3 + PPT | ScanNet | ✓   | 8   | 78.5% | [link](https://github.com/Pointcept/Pointcept/blob/main/configs/scannet/semseg-pt-v3m1-1-ppt-extreme.py) | [link](https://huggingface.co/Pointcept/PointTransformerV3/tensorboard) | [link](https://huggingface.co/Pointcept/PointTransformerV3/tree/main/scannet-semseg-pt-v3m1-1-ppt-extreme) |
| PTv3 | ScanNet200 | ✗   | 4   | 35.3% | [link](https://github.com/Pointcept/Pointcept/blob/main/configs/scannet200/semseg-pt-v3m1-0-base.py) | [link](https://huggingface.co/Pointcept/PointTransformerV3/tensorboard) | [link](https://huggingface.co/Pointcept/PointTransformerV3/tree/main/scannet200-semseg-pt-v3m1-0-base) |
| PTv3 + PPT | ScanNet200 | ✓ (f.t.) | 4   |     |     |     |     |
| PTv3 | S3DIS (Area5) | ✗   | 4   | 73.6% | [link](https://github.com/Pointcept/Pointcept/blob/main/configs/s3dis/semseg-pt-v3m1-0-rpe.py) | [link](https://huggingface.co/Pointcept/PointTransformerV3/tensorboard) | [link](https://huggingface.co/Pointcept/PointTransformerV3/tree/main/s3dis-semseg-pt-v3m1-0-rpe) |
| PTv3 + PPT | S3DIS (Area5) | ✓   | 8   | 75.4% | [link](https://github.com/Pointcept/Pointcept/blob/main/configs/s3dis/semseg-pt-v3m1-1-ppt-extreme.py) | [link](https://huggingface.co/Pointcept/PointTransformerV3/tensorboard) | [link](https://huggingface.co/Pointcept/PointTransformerV3/tree/main/s3dis-semseg-pt-v3m1-1-ppt-extreme) |

### [](https://huggingface.co/Pointcept/PointTransformerV3#2-outdoor-semantic-segmentation)
2\. Outdoor semantic segmentation

| Model | Benchmark | Additional Data | Num GPUs | Val mIoU | Config | Tensorboard | Exp Record |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PTv3 | nuScenes | ✗   | 4   | 80.3 | [link](https://github.com/Pointcept/Pointcept/blob/main/configs/nuscenes/semseg-pt-v3m1-0-base.py) | [link](https://huggingface.co/Pointcept/PointTransformerV3/tensorboard) | [link](https://huggingface.co/Pointcept/PointTransformerV3/tree/main/nuscenes-semseg-pt-v3m1-0-base) |
| PTv3 + PPT | nuScenes | ✓   | 8   |     |     |     |     |
| PTv3 | SemanticKITTI | ✗   | 4   |     |     |     |     |
| PTv3 + PPT | SemanticKITTI | ✓   | 8   |     |     |     |     |
| PTv3 | Waymo | ✗   | 4   | 71.2 | [link](https://github.com/Pointcept/Pointcept/blob/main/configs/waymo/semseg-pt-v3m1-0-base.py) | [link](https://huggingface.co/Pointcept/PointTransformerV3/tensorboard) | [link](https://huggingface.co/Pointcept/PointTransformerV3/tree/main/waymo-semseg-pt-v3m1-0-base)<br> (log only) |
| PTv3 + PPT | Waymo | ✓   | 8   |     |     |     |     |

*   Model weights trained with Waymo Open Dataset cannot be released due to the regulations.

Downloads last month

\-

Downloads are not tracked for this model. [How to track](https://huggingface.co/docs/hub/models-download-stats)

Inference Providers [NEW](https://huggingface.co/docs/inference-providers)

This model isn't deployed by any Inference Provider. [🙋 Ask for provider support](https://huggingface.co/spaces/huggingface/InferenceSupport/discussions/new?title=Pointcept/PointTransformerV3&description=React%20to%20this%20comment%20with%20an%20emoji%20to%20vote%20for%20%5BPointcept%2FPointTransformerV3%5D(%2FPointcept%2FPointTransformerV3)%20to%20be%20supported%20by%20Inference%20Providers.%0A%0A(optional)%20Which%20providers%20are%20you%20interested%20in%3F%20(Novita%2C%20Hyperbolic%2C%20Together%E2%80%A6)%0A)

Model tree for Pointcept/PointTransformerV3[](https://huggingface.co/docs/hub/model-cards#specifying-a-base-model)

-------------------------------------------------------------------------------------------------------------------

Finetunes

[2 models](https://huggingface.co/models?other=base_model:finetune:Pointcept/PointTransformerV3)

Space using Pointcept/PointTransformerV3 1
------------------------------------------