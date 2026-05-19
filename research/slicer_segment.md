# Source: https://github.com/mazurowski-lab/SlicerSegmentHumanBody

[Skip to content](https://github.com/mazurowski-lab/SlicerSegmentHumanBody#start-of-content)
  

You signed in with another tab or window. [Reload](https://github.com/mazurowski-lab/SlicerSegmentHumanBody)
 to refresh your session. You signed out in another tab or window. [Reload](https://github.com/mazurowski-lab/SlicerSegmentHumanBody)
 to refresh your session. You switched accounts on another tab or window. [Reload](https://github.com/mazurowski-lab/SlicerSegmentHumanBody)
 to refresh your session. Dismiss alert

[mazurowski-lab](https://github.com/mazurowski-lab) / **[SlicerSegmentHumanBody](https://github.com/mazurowski-lab/SlicerSegmentHumanBody)** Public

*   [Notifications](https://github.com/login?return_to=%2Fmazurowski-lab%2FSlicerSegmentHumanBody)
     You must be signed in to change notification settings
*   [Fork 6](https://github.com/login?return_to=%2Fmazurowski-lab%2FSlicerSegmentHumanBody)
    
*   [Star 15](https://github.com/login?return_to=%2Fmazurowski-lab%2FSlicerSegmentHumanBody)
    

 [](https://github.com/mazurowski-lab/SlicerSegmentHumanBody)

 main

[Branches](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/branches)
[Tags](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/tags)

[](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/branches)
[](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/tags)

Go to file

Code

Open more actions menu

Folders and files
-----------------

| Name |     | Name | Last commit message | Last commit date |
| --- | --- | --- | --- |
| Latest commit<br>-------------<br><br>History<br>-------<br><br>[45 Commits](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/commits/main/)<br><br>[](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/commits/main/)<br>45 Commits |     |     |
| [Screenshots](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/tree/main/Screenshots "Screenshots") |     | [Screenshots](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/tree/main/Screenshots "Screenshots") |     |     |
| [SegmentHumanBody](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/tree/main/SegmentHumanBody "SegmentHumanBody") |     | [SegmentHumanBody](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/tree/main/SegmentHumanBody "SegmentHumanBody") |     |     |
| [.gitignore](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/blob/main/.gitignore ".gitignore") |     | [.gitignore](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/blob/main/.gitignore ".gitignore") |     |     |
| [CMakeLists.txt](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/blob/main/CMakeLists.txt "CMakeLists.txt") |     | [CMakeLists.txt](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/blob/main/CMakeLists.txt "CMakeLists.txt") |     |     |
| [LICENSE.md](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/blob/main/LICENSE.md "LICENSE.md") |     | [LICENSE.md](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/blob/main/LICENSE.md "LICENSE.md") |     |     |
| [README.md](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/blob/main/README.md "README.md") |     | [README.md](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/blob/main/README.md "README.md") |     |     |
| [bone\_sam.pth](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/blob/main/bone_sam.pth "bone_sam.pth") |     | [bone\_sam.pth](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/blob/main/bone_sam.pth "bone_sam.pth") |     |     |
| View all files |     |     |

Repository files navigation
---------------------------

SegmentHumanBody
================

[](https://github.com/mazurowski-lab/SlicerSegmentHumanBody#segmenthumanbody)

[![arXiv Paper](https://camo.githubusercontent.com/8efd864f6aa85c13f3320cbb3cc7879e06b101dfea6d224888e67dcb47549903/68747470733a2f2f696d672e736869656c64732e696f2f62616467652f61725869762d323430312e31323937342d6f72616e67652e7376673f7374796c653d666c6174)](https://arxiv.org/abs/2401.12974)
 [![arXiv Paper](https://camo.githubusercontent.com/3c5d2d23e8e2242d3f0bdd8e5ce2cffb4014a5a7b8257197c518c7bf332219f3/68747470733a2f2f696d672e736869656c64732e696f2f62616467652f61725869762d323530352e30313835342d6f72616e67652e7376673f7374796c653d666c6174)](https://www.arxiv.org/abs/2505.01854)

SegmentHumanBody aims to asist its users in segmenting medical data on [3D Slicer](https://github.com/Slicer/Slicer)
 by integrating the [SegmentAnyBone](https://github.com/mazurowski-lab/SegmentAnyBone)
, and [SLM-SAM2](https://github.com/mazurowski-lab/SLM-SAM2)
 developed by Mazurowski Lab.

License
-------

[](https://github.com/mazurowski-lab/SlicerSegmentHumanBody#license)

The repository is licensed under the [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

Installation via GitHub Repository
----------------------------------

[](https://github.com/mazurowski-lab/SlicerSegmentHumanBody#installation-via-github-repository)

You can clone this repository by running the following command:

    git clone https://github.com/mazurowski-lab/SlicerSegmentHumanBody.git
    

After cloning the repository, you need to introduce the extension to 3D Slicer. Please go to Modules > Developer Tools > Extension Wizard on 3D Slicer and click 'Select Extension' button. You should select the root folder that contains this repository in the pop-up. If you don't get any error on Python terminal, that means you are ready to use the extension!

Usage
-----

[](https://github.com/mazurowski-lab/SlicerSegmentHumanBody#usage)

### Preparation

[](https://github.com/mazurowski-lab/SlicerSegmentHumanBody#preparation)

*   Load an image to be segmented.
*   Choose **Modules > Segmentation > SegmentHumanBody** module in the module selector. The first time the module is started, it will ask permission to install pytorch. Give permission and wait several minutes for the installation to complete. The application will not be responsive during the installation.
*   Click "Configure labels in the segment editor" button to create a label for each structure that will be segmented. For example, "hip" and "femur".
*   Go back to **SegmentHumanBody** module by clicking the green left arrow on the module toolbar. You are ready to segment now!

### Automatic Segmentation

[](https://github.com/mazurowski-lab/SlicerSegmentHumanBody#automatic-segmentation)

[![](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/raw/main/Screenshots/sws1.png)](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/blob/main/Screenshots/sws1.png)
 [![](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/raw/main/Screenshots/sws2.png)](https://github.com/mazurowski-lab/SlicerSegmentHumanBody/blob/main/Screenshots/sws2.png)

*   Click "Run Automatic Segmentation" button and wait until the processing is completed (it may take some time based on number of slices). SegmentAnyBone will run in automated mode and will segment bones in each slice it can detect. This is going to be a binary segmentation (e.g. bone vs no-bone). To assign labels to different object of interests in slices, you can use label assignment feature:
*   For each structure of interest: choose a label to assign (above the "Run automatic segmentation" button, for example: "hip") and click "Assign label (2D)" or "Assign label (3D)" button
    *   **2D Label Assignment:** Change label of the connected component _only in the current slice_. You should first place a prompt point on the object of interest whose label you want to change and click Assign Label (2D) button. Label of the object of interest will be changed only on that particular slice.
    *   **3D Label Assignment:** Change label of the connected component _through consecutive slices in 3D_. You should first place a prompt point on the object of interest whose label you want to change. Then, you should click Assign Label (3D) button. Label of the connected component through consecutive slices will be changed.

### Prompt Based Segmenta