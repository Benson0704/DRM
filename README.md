# DRM (Dimension-level Reward Model)

**From Answer to Think: Multidimensional Supervision of the Reasoning Process for Large Language Models**

Beining Wang<sup>1,2</sup>, Weihang Su<sup>1</sup>, Hongtao Tian<sup>2</sup>, Tao Yang<sup>2</sup>,<br>
Yujia Zhou<sup>1</sup>, Ting Yao<sup>2</sup>, Qingyao Ai<sup>1</sup>, Yiqun Liu<sup>1</sup>

<sup>1</sup> Tsinghua University &emsp; <sup>2</sup> WeChat Search, Tencent Inc.

**EACL 2027** · [arXiv](https://arxiv.org/abs/2510.11457) · [BibTeX](#citation)

DRM scores a model's reasoning for confidence, relevance, and coherence without requiring step annotations.

![DRM, outcome supervision, and step-level supervision on the same reasoning task.](mainfig.png)

For GRPO, see the [DRM reward function](works/GRPO/reward.py) and the [WeChat-YATT training framework](https://github.com/Tencent/Wechat-YATT).

## Citation

```bibtex
@inproceedings{wang2027drm,
  title     = {From {Answer} to {Think}: Multidimensional Supervision of the Reasoning Process for Large Language Models},
  author    = {Wang, Beining and Su, Weihang and Tian, Hongtao and Yang, Tao and
               Zhou, Yujia and Yao, Ting and Ai, Qingyao and Liu, Yiqun},
  booktitle = {EACL 2027},
  year      = {2027},
  publisher = {Association for Computational Linguistics}
}
```
