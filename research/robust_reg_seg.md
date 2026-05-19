# Source: https://arxiv.org/html/2504.03602v1

HTML conversions [sometimes display errors](https://info.dev.arxiv.org/about/accessibility_html_error_messages.html)
 due to content that did not convert correctly from the source. This paper uses the following packages that are not yet supported by the HTML conversion tool. Feedback on these issues are not necessary; they are known and are being worked on.

*   failed: circledsteps
*   failed: epic

Authors: achieve the best HTML results from your LaTeX submissions by following these [best practices](https://info.arxiv.org/help/submit_latex_best_practices.html)
.

[License: CC BY 4.0](https://info.arxiv.org/help/license/index.html#licenses-available)

arXiv:2504.03602v1 \[cs.CV\] 04 Apr 2025

Robust Human Registration with Body Part Segmentation on Noisy Point Clouds
===========================================================================

Report issue for preceding element

Kai Lascheit1     Daniel Barath1,4     Marc Pollefeys1,2    Leonidas Guibas3     Francis Engelmann3  
1ETH Zurich       2Microsoft       3Stanford University       4Google      

Report issue for preceding element

###### Abstract

Report issue for preceding element  

Registering human meshes to 3D point clouds is essential for applications such as augmented reality and human-robot interaction but often yields imprecise results due to noise and background clutter in real-world data. We introduce a hybrid approach that incorporates body-part segmentation into the mesh fitting process, enhancing both human pose estimation and segmentation accuracy. Our method first assigns body part labels to individual points, which then guide a two-step SMPL-X fitting: initial pose and orientation estimation using body part centroids, followed by global refinement of the point cloud alignment. Additionally, we demonstrate that the fitted human mesh can refine body part labels, leading to improved segmentation. Evaluations on the cluttered and noisy real-world datasets InterCap, EgoBody, and BEHAVE show that our approach significantly outperforms prior methods in both pose estimation and segmentation accuracy. Code and results are available on our project website: [https://segfit.github.io](https://segfit.github.io/)

Report issue for preceding element

![[Uncaptioned image]](https://arxiv.org/html/2504.03602v1/extracted/6336982/figures/teaser2.jpg)  

|     |     |     |     |     |
| --- | --- | --- | --- | --- |
| Input Point Cloud | Ground Truth | ArtEq \[[11](https://arxiv.org/html/2504.03602v1#bib.bib11)<br>\] | NICP \[[21](https://arxiv.org/html/2504.03602v1#bib.bib21)<br>\] | SegFit (Ours) |

Figure 1: Our method SegFit reconstructs human poses from point clouds using body part segmentation and the SMPL-X model \[[23](https://arxiv.org/html/2504.03602v1#bib.bib23)\
\]. We showcase SMPL-X fitting results on the EgoBody dataset \[[31](https://arxiv.org/html/2504.03602v1#bib.bib31)\
\], and compare to the state-of-the-art methods ArtEq \[[11](https://arxiv.org/html/2504.03602v1#bib.bib11)\
\] and NICP \[[21](https://arxiv.org/html/2504.03602v1#bib.bib21)\
\].

Report issue for preceding element

1 Introduction
--------------

Report issue for preceding element

Registering parametric human meshes to 3D point clouds requires estimating both human pose and shape parameters. Accurately capturing the nuances of human movement and form is essential for various applications, from generating realistic virtual avatars \[[27](https://arxiv.org/html/2504.03602v1#bib.bib27)\
, [25](https://arxiv.org/html/2504.03602v1#bib.bib25)\
\] to enhancing human-robot interactions \[[2](https://arxiv.org/html/2504.03602v1#bib.bib2)\
, [18](https://arxiv.org/html/2504.03602v1#bib.bib18)\
\]. While fitting a parametric human body model to 3D data (e.g., from LiDAR or Kinect) is a crucial step in these applications, the absence of contextual cues and the presence of noisy, cluttered environments often result in suboptimal fits. In contrast, this work explores how leveraging body parts can significantly improve fitting accuracy. Towards that end, we introduce a novel method that integrates body part segmentation with pose fitting for partial, noisy, and cluttered 3D point clouds.

Report issue for preceding element

In recent years, parametric models like SMPL \[[19](https://arxiv.org/html/2504.03602v1#bib.bib19)\
\] and its extension SMPL-X \[[23](https://arxiv.org/html/2504.03602v1#bib.bib23)\
\] have become the de facto standard for describing 3D human poses and shapes. These models are typically fitted to point cloud data using either gradient-based optimization \[[10](https://arxiv.org/html/2504.03602v1#bib.bib10)\
, [6](https://arxiv.org/html/2504.03602v1#bib.bib6)\
, [23](https://arxiv.org/html/2504.03602v1#bib.bib23)\
\] or neural networks \[[17](https://arxiv.org/html/2504.03602v1#bib.bib17)\
, [16](https://arxiv.org/html/2504.03602v1#bib.bib16)\
\]. Advancements in body part segmentation—assigning anatomical labels to points in a 3D cloud—have unlocked new opportunities in computer graphics, healthcare, and autonomous systems. However, existing methods often struggle in real-world scenarios involving complex poses, occlusions, multi-person interactions, and human-object occlusions.

Report issue for preceding element

Many approaches rely on synthetic datasets \[[20](https://arxiv.org/html/2504.03602v1#bib.bib20)\
, [1](https://arxiv.org/html/2504.03602v1#bib.bib1)\
\], leading to performance degradation when faced with the variability of in-the-wild data \[[22](https://arxiv.org/html/2504.03602v1#bib.bib22)\
\]. Furthermore, these methods frequently fail to generalize to unseen body poses and varying sensor noise, limiting their effectiveness in practical applications. To address these limitations, we propose a hybrid framework that merges pose fitting and body part segmentation, allowing each to refine the other. This refinement not only improves pose fitting but also enhances the initial segmentation, enabling further fine-tuning of the segmentation network. We begin with an initial segmentation from the Human3D network \[[26](https://arxiv.org/html/2504.03602v1#bib.bib26)\
\], which provides a coarse assignment of points to body parts and is already fine-tuned on in-the-wild data  \[[31](https://arxiv.org/html/2504.03602v1#bib.bib31)\
\]. This segmentation serves as the foundation for a two-step optimization procedure that fits the SMPL-X model to the human point clouds. First, body-part centroids guide an approximate alignment of the model pose and orientation \[[6](https://arxiv.org/html/2504.03602v1#bib.bib6)\
, [29](https://arxiv.org/html/2504.03602v1#bib.bib29)\
\], establishing a robust initial configuration. Second, the model is refined by considering all points in the cloud, thereby capturing more nuanced pose and shape information \[[23](https://arxiv.org/html/2504.03602v1#bib.bib23)\
, [17](https://arxiv.org/html/2504.03602v1#bib.bib17)\
\]. Throughout this process, we incorporate a pose prior \[[23](https://arxiv.org/html/2504.03602v1#bib.bib23)\
\] to ensure anatomically plausible body configurations, mitigating errors caused by occlusions or missing data. After fitting, we reassign body parts to the 3D point cloud via majority voting over nearest neighbors \[[12](https://arxiv.org/html/2504.03602v1#bib.bib12)\
, [24](https://arxiv.org/html/2504.03602v1#bib.bib24)\
\], yielding a segmentation more accurate than the initial prediction. By uniting part segmentation and mesh fitting, our approach more effectively generalizes to diverse environments and remains robust under challenging conditions.

Report issue for preceding element

We evaluate our approach on three complex datasets – InterCap \[[14](https://arxiv.org/html/2504.03602v1#bib.bib14)\
\], EgoBody \[[31](https://arxiv.org/html/2504.03602v1#bib.bib31)\
\], and BEHAVE \[[5](https://arxiv.org/html/2504.03602v1#bib.bib5)\
\] – featuring occlusions, multiple interacting subjects, and human-object interactions. Compared to other lead