# [NeurIPS 2026] Overcoming Kernel Redundancy for Scaling Logic Gate Networks

### [Overcoming Kernel Redundancy for Scaling Logic Gate Networks](https://arxiv.org/abs/2610.01069)

**Sejin Park**, Hongjae Lee, Changwoo Han, Seung-Won Jung  
Conference on Neural Information Processing Systems (**NeurIPS 2026**)

---

This repository currently provides the implementation of the **function-aware Tree Edit Distance (TED)** used in our paper to analyze kernel diversity in logic gate networks.

## Logic Tree Edit Distance

The proposed metric measures the functional diversity of logic kernels by comparing the truth-table outputs of corresponding Boolean gates within logic trees.

The analysis script provides:

- **Mean TED**
- **Normalized Mean TED**

Higher TED values indicate greater functional diversity among logic kernels.

## Code Availability

The TED analysis code is currently available. The training and inference code for EDLK is temporarily unavailable.

## Citation

If you find our work useful, please cite:

Park et al., *Overcoming Kernel Redundancy for Scaling Logic Gate Networks*, NeurIPS 2026.
