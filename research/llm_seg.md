# Source: https://arxiv.org/html/2404.08767v1

HTML conversions [sometimes display errors](https://info.dev.arxiv.org/about/accessibility_html_error_messages.html)
 due to content that did not convert correctly from the source. This paper uses the following packages that are not yet supported by the HTML conversion tool. Feedback on these issues are not necessary; they are known and are being worked on.

*   failed: epic

Authors: achieve the best HTML results from your LaTeX submissions by following these [best practices](https://info.arxiv.org/help/submit_latex_best_practices.html)
.

[License: arXiv.org perpetual non-exclusive license](https://info.arxiv.org/help/license/index.html#licenses-available)

arXiv:2404.08767v1 \[cs.CV\] 12 Apr 2024

LLM-Seg: Bridging Image Segmentation and Large Language Model Reasoning
=======================================================================

Report issue for preceding element

Junchi Wang  
ETH Zurich  
   Lei Ke  
ETH Zurich

Report issue for preceding element

###### Abstract

Report issue for preceding element

Understanding human instructions to identify the target objects is vital for perception systems. In recent years, the advancements of Large Language Models (LLMs) have introduced new possibilities for image segmentation. In this work, we delve into reasoning segmentation, a novel task that enables segmentation system to reason and interpret implicit user intention via large language model reasoning and then segment the corresponding target. Our work on reasoning segmentation contributes on both the methodological design and dataset labeling. For the model, we propose a new framework named LLM-Seg. LLM-Seg effectively connects the current foundational Segmentation Anything Model and the LLM by mask proposals selection. For the dataset, we propose an automatic data generation pipeline and construct a new reasoning segmentation dataset named LLM-Seg40K. Experiments demonstrate that our LLM-Seg exhibits competitive performance compared with existing methods. Furthermore, our proposed pipeline can efficiently produce high-quality reasoning segmentation datasets. The LLM-Seg40K dataset, developed through this pipeline, serves as a new benchmark for training and evaluating various reasoning segmentation approaches. Our code, models and dataset are at [https://github.com/wangjunchi/LLMSeg](https://github.com/wangjunchi/LLMSeg)
.

Report issue for preceding element

1 Introduction
--------------

Report issue for preceding element

![Refer to caption](https://arxiv.org/html/2404.08767v1/extracted/2404.08767v1/images/teaser_final_small.drawio.png)

Figure 1: Our LLM-Seg model integrates multiple foundation models including LLaVA \[[23](https://arxiv.org/html/2404.08767v1#bib.bib23)\
\], Segment Anything Model \[[14](https://arxiv.org/html/2404.08767v1#bib.bib14)\
\], and DINOv2 \[[27](https://arxiv.org/html/2404.08767v1#bib.bib27)\
\]. The Segment Anything Model and DINOv2 generate mask proposals and embeddings. LLaVA is responsible for perceiving the input image and question, and it outputs a special <SEG\>expectationSEG<\\text{SEG}>< SEG > token to guide the mask selection module.

Report issue for preceding element

Traditional image segmentation requires explicit target objects or pre-define categories for pixel-level classification. However, a broad spectrum of open-world applications require the segmentation system to understand and interact with more complicated human instructions, such as home robots \[[18](https://arxiv.org/html/2404.08767v1#bib.bib18)\
\], self-driving \[[8](https://arxiv.org/html/2404.08767v1#bib.bib8)\
\], and augmented reality \[[15](https://arxiv.org/html/2404.08767v1#bib.bib15)\
\].

Report issue for preceding element

In recent years, the development of vision-language pre-trained models like CLIP \[[28](https://arxiv.org/html/2404.08767v1#bib.bib28)\
\], has shifted image segmentation from close-set segmentation, where targets must belong to a predefined set of categories, to open-vocabulary segmentation, enabling adaptation to unseen categories. By unifying text and image into the same feature spaces, these models significantly reduce the cost of training across new datasets, thereby broadening the applicability of image segmentation tasks. However, the scope of open-vocabulary segmentation remains constrained to the vocabulary or phrase level, lacking the ability to understand long and complex text prompts.

Report issue for preceding element

The recent success of Large Language Models (LLM) \[[2](https://arxiv.org/html/2404.08767v1#bib.bib2)\
, [3](https://arxiv.org/html/2404.08767v1#bib.bib3)\
, [4](https://arxiv.org/html/2404.08767v1#bib.bib4)\
, [6](https://arxiv.org/html/2404.08767v1#bib.bib6)\
, [30](https://arxiv.org/html/2404.08767v1#bib.bib30)\
\] brings new possibilities to how the segmentation target is defined. The state-of-the-art LLM models such as ChatGPT and LLama \[[30](https://arxiv.org/html/2404.08767v1#bib.bib30)\
\] show incredible reasoning ability and can answer complex questions. To transfer the reasoning ability of LLM into image segmentation, \[[16](https://arxiv.org/html/2404.08767v1#bib.bib16)\
\] proposes Reasoning Segmentation. This new image segmentation task requires the model to segment the target based on a question asked by a human. Reasoning Segmentation is a more challenging task because it requires strong reasoning ability to find out the segmentation target, as well as its unclear granularity of the target. However, the application of Reasoning Segmentation is more extensive and dynamic.

Report issue for preceding element

In this work, we propose LLM-Seg: a two-stage method that combines vision language model (VLM) and vision foundation models. We define our method as two-stage because it decouples processes of prompt understanding and image segmentation. In our LLM-Seg, a frozen Segment Anything Model is utilized to generate a series of mask proposals. We adopt the LLaVA, which is one of the state-of-the-art VLMs, to receive the prompt from the user and select from the mask proposals. We prefer the two-stage method over an end-to-end method such as \[[16](https://arxiv.org/html/2404.08767v1#bib.bib16)\
\] for the following reasons. Firstly, current vision foundation models, exemplified by the Segment Anything Model (SAM) \[[14](https://arxiv.org/html/2404.08767v1#bib.bib14)\
\], have been trained using extensive datasets and substantial GPU resources. Consequently, fine-tuning such models with limited data could harm their performance and generality. Secondly, the two-stage method is more flexible in the choice of components. Finally, decoupling the reasoning part and segmentation could simplify the learning target, resulting in faster convergence during training.

Report issue for preceding element

One challenge for the research of reasoning segmentation is the scarcity of datasets. In response to this challenge, we additionally propose a new method that leverages ChatGPT-4 to process existing semantic segmentation datasets and automatically generate a dataset tailored for reasoning segmentation. Utilizing the ChatGPT-4 API enables the generation of high-quality questions for training and evaluation. Furthermore, reusing existing semantic segmentation datasets alleviates the burden of annotating new images, and ensures high-quality ground truth data for the dataset.

Report issue for preceding element

The contribution of our research are delineated as follows:

Report issue for preceding element

*   •
    
    We introduce LLM-Seg, a novel two-stage method tailored for the task of reasoning segmentation.
    
    Report issue for preceding element
    
*   •
    
    We develop a low-cost and efficient data generation pipeline for reasoning segmentation, capitalizing on the advanced capabilities of ChatGPT-4.
    
    Report issue for preceding element
    
*   •
    
    We propose the LLM-Seg40K, a large-scale reasoning segmentation dataset for model training and 