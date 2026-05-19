# Source: https://human-3d.github.io/

Human3D 🧑‍🤝‍🧑  

3D Segmentation of Humans in Point Clouds with Synthetic Data


===================================================================================

ICCV 2023
=========

[Ayça Takmaz](https://aycatakmaz.github.io/)
\*1, [Jonas Schult](https://jonasschult.github.io/)
\*2, [Irem Kaftan](https://ikaftan.github.io/)
†1, [Mertcan Akçay](https://cmakcay.github.io/)
†1, [Bastian Leibe](https://www.vision.rwth-aachen.de/person/1/)
2, [Robert Sumner](https://studios.disneyresearch.com/people/bob-sumner/)
1,  
[Francis Engelmann](https://francisengelmann.github.io/)
1,3, [Siyu Tang](https://inf.ethz.ch/people/person-detail.MjYyNzgw.TGlzdC8zMDQsLTg3NDc3NjI0MQ==.html)
1

1ETH Zürich, Switzerland 2RWTH Aachen University, Germany 1ETH AI Center, Switzerland \*,†equal contribution

[arXiv](https://arxiv.org/abs/2212.00786) [Paper](https://human-3d.github.io/assets/Human3D_paper.pdf) [Video](https://human-3d.github.io/#explanatory-video) [Code](https://github.com/human-3d/Human3D) [Dataset](https://human-3d.github.io/dataset) [EgoBody Visualizations](https://omnomnom.vision.rwth-aachen.de/data/human3d/visualizations/egobody/)
 [BibTeX](https://human-3d.github.io/#bibtex)

![](https://human-3d.github.io/assets/teaser.jpg)

Abstract
--------

**TL;DR: We propose the first multi-human body-part segmentation model, called Human3D 🧑‍🤝‍🧑, that directly operates on 3D scenes. In an extensive analysis, we validate the benefits of training on synthetic data on multiple baselines and tasks.**  
  
Segmenting humans in 3D indoor scenes has become increasingly important with the rise of human-centered robotics and AR/VR applications. To this end, we propose the task of joint 3D human semantic segmentation, instance segmentation and multi-human body-part segmentation. Few works have attempted to directly segment humans in cluttered 3D scenes, which is largely due to the lack of annotated training data of humans interacting with 3D scenes. We address this challenge and propose a framework for generating training data of synthetic humans interacting with real 3D scenes. Furthermore, we propose a novel transformer-based model, Human3D, which is the first end-to-end model for segmenting multiple human instances and their body-parts in a unified manner. The key advantage of our synthetic data generation framework is its ability to generate diverse and realistic human-scene interactions, with highly accurate ground truth. Our experiments show that pre-training on synthetic data improves performance on a wide variety of 3D human segmentation tasks. Finally, we demonstrate that Human3D outperforms even task-specific state-of-the-art 3D segmentation methods.

Explanatory Video
-----------------

 Your browser does not support the video tag.

Point Cloud from iPhone LiDAR
-----------------------------

 Your browser does not support the video tag.

Remarkably, our approach generalizes to out-of-distribution examples. Although trained on synthetic data and real Kinect depth data, Human3D shows promising results on reconstructed point clouds scanned with an iPhone LiDAR sensor.

Depth from Kinect Sensor
------------------------

 Your browser does not support the video tag.

Human3D shows smooth and robust predictions on videos recorded with the Kinect Depth Sensor.

Synthetic Pretraining
---------------------

![Original Image](https://human-3d.github.io/assets/without_synthetic_pretraining.jpg)

![Modified Image](https://human-3d.github.io/assets/with_synthetic_pretraining.jpg)

**Only EgoBody data:** We observe that models trained only on EgoBody data do not generalize to scenes with more than 2 humans. Here we can see that the instance masks of two people leak into the third person's mask on the right. The reason for this is that the EgoBody dataset only contains scenes with less than 3 people at the same time. When only trained on EgoBody, Human3D inevitably learns this bias and consequently fails for scenes with more than 2 people.  
**Pretrained with synthetic data:** In contrast, our synthetic dataset consists of scenes with up to 10 people. Human3D, pre-trained on synthetic data and fine-tuned on real EgoBody data, shows significantly better results for scenes with a larger number of people.  
  
**We conclude that pre-training with synthetic data helps to segment humans in 3D point clouds!**

Related Work
------------

[PointHPS: Cascaded 3D Human Pose and Shape Estimation from Point Clouds](https://caizhongang.github.io/projects/PointHPS/)

Publication
-----------

[![](https://human-3d.github.io/assets/paper_preview.jpg)](https://arxiv.org/abs/2212.00786)

BibTeX
------

    
    @inproceedings{human3d,
        title     = {{3D Segmentation of Humans in Point Clouds with Synthetic Data}},
        author    = {Takmaz, Ay\c{c}a and Schult, Jonas and Kaftan, Irem and Ak\c{c}ay, Mertcan 
                      and Leibe, Bastian and Sumner, Robert and Engelmann, Francis and Tang, Siyu},
        booktitle = {{Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)}},
        year      = {2023}
      }