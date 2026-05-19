SegFit  

Robust Human Registration with Body Part Segmentation on Noisy Point Clouds


=======================================================================================

[Kai Lascheit](https://www.linkedin.com/in/kai-lascheit-985658219/)
1,  
[Daniel Barath](https://www.linkedin.com/in/d%C3%A1niel-bar%C3%A1th-3a489092/)
1, 4, [Marc Pollefeys](https://people.inf.ethz.ch/pomarc/)
1, 2, [Leonidas Guibas](https://segfit.github.io/)
3, [Francis Engelmann](https://francisengelmann.github.io/)
3

1ETH Zürich 2Microsoft 3Stanford University 4Google

[Paper](https://segfit.github.io/static/pdf/segfit.pdf) [arXiv](https://arxiv.org/pdf/2504.03602) [Code](https://github.com/segfit/segfit)

![](https://segfit.github.io/static/images/teaser.jpg)  
  

**SegFit** reconstructs human poses from point clouds using body part segmentation and the SMPL-X model.
--------------------------------------------------------------------------------------------------------

Abstract
--------

Registering human meshes to 3D point clouds is essential for applications such as augmented reality and human-robot interaction but often yields imprecise results due to noise and background clutter in real-world data. We introduce a hybrid approach that incorporates body part segmentation into the mesh fitting process, enhancing both human pose estimation and segmentation accuracy. Our method first assigns body part labels to individual points, which then guide a two-step SMPL-X fitting: initial pose and orientation estimation using body part centroids, followed by global refinement of the point cloud alignment. By leveraging semantic information from segmentation, our approach ensures robust alignment even with occlusions or missing data. Furthermore, it generalizes across diverse datasets without requiring extensive manual annotations or dataset-specific tuning. Additionally, we demonstrate that the fitted human mesh can refine body part labels, leading to improved segmentation. Evaluations on the challenging real-world datasets InterCap, EgoBody, and BEHAVE show that our approach significantly outperforms prior methods in both pose estimation and segmentation accuracy.

Explanatory Video
-----------------

 Your browser does not support the video tag.

Qualitative results
-------------------

  

Example outputs of SegFit on the EgoBody dataset. From left to right: the input single-view point cloud showing the full scene including multiple humans, clutter and background, registered human meshes by SegFit from the front and side perspective, the refined body-part segmentation by SegFit.

![](https://segfit.github.io/static/images/quali.jpg)