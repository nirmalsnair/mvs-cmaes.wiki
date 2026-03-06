## Design Decisions

This page explains the main design choices behind the implementation.

## Similarity Measures

### Why ZNCC?

ZNCC (Zero-mean Normalized Cross-Correlation) is used for textured regions.

* ZNCC is simple and computationally efficient compared to feature-based methods.
* Patch-based similarity reduces noise sensitivity compared to pixel-wise matching.
* Using a small patch size allows the method to capture fine geometric details, producing sharper reconstructions than feature-based descriptors that rely on larger support regions.

### Why DAISY?

DAISY is used for homogeneous or weakly textured regions, where patch-based matching becomes unreliable.

* Designed for dense wide-baseline matching.
* More robust than patch-based methods in homogeneous or weakly textured regions.
* Efficient implementations are available in OpenCV.

### Why not SIFT or SURF?

* SIFT and SURF are designed primarily for sparse keypoint matching, while this pipeline requires dense per-pixel descriptors.
* These algorithms were historically patented and are not always included in default OpenCV builds.
* DAISY is specifically designed for dense stereo matching, making it more suitable here.

### Why not deep learning descriptors?

* Learned descriptors require training data and additional compute resources.
* They introduce extra dependencies and complexity.
* DAISY provides a good trade-off between performance and simplicity without requiring training.

## Optimization

### Why evolutionary computation (EC)?

Depth estimation leads to a noisy and non-convex search space with multiple local minima.
Evolutionary algorithms are well suited for this type of optimization because they:

* Explore the search space globally
* Do not require gradient information
* Are robust to noisy objective functions

### Why CMA-ES?

The implementation uses CMA-ES (Covariance Matrix Adaptation Evolution Strategy) as the default optimizer.

* CMA-ES is an effective and well-established evolutionary strategy for continuous optimization.
* Requires relatively few hyperparameters compared to other EC algorithms.
* Works well for low-dimensional continuous search problems such as per-pixel depth estimation.

### Why not local optimization methods?

Local optimizers (e.g., gradient descent or Nelder–Mead):

* Can easily get trapped in local minima
* Often require gradient information, which is not available here
* Perform poorly when the similarity landscape is noisy or multi-modal

### Why PyGMO?

The implementation uses PyGMO to run the evolutionary optimization.

* PyGMO provides a large collection of global and local optimization algorithms.
* Supports parallel execution and custom objective functions.
* Simplifies integration of evolutionary optimization into Python workflows.

A complete list of available algorithms can be found here: https://esa.github.io/pygmo2/overview.html#list-of-algorithms

Different optimizers can be tested by modifying the algorithm used in `modules/ec.py`.

## Implementation Choices

### Why shared-memory multiprocessing?

Depth estimation is computationally expensive and each pixel can be processed independently.

Using shared-memory multiprocessing allows:

* Efficient parallel execution across CPU cores
* Multiple processes to access the same image data without copying
* Reduced memory overhead when working with large images or datasets

### Why Numba?

Depth estimation requires evaluating the similarity (fitness) function many times during optimization.

Numba accelerates performance by:

* JIT-compiling Python numerical code to machine code
* Optimizing loops and array operations
* Significantly reducing the runtime of ZNCC and fitness evaluations

This provides near C-like performance for critical parts of the pipeline.

For more information, see the Numba documentation: https://numba.pydata.org/

---

## Depth Map Processing

### Why merge depth maps?

Different matching methods perform better in different regions:

* ZNCC works well in textured regions
* DAISY performs better in homogeneous regions

Merging depth maps based on distance to image edges allows the pipeline to combine the strengths of both methods.

## Why adaptive median smoothing?

Depth estimates can be noisy, particularly in flat or weakly textured regions.

Adaptive median filtering:

* Smooths noise in homogeneous regions
* Preserves depth discontinuities near edges by using smaller filters near boundaries

## Why cross-view consistency checks?

Even after filtering, some depth estimates may still be incorrect due to occlusions, reflections, or photometric ambiguities.

Cross-view consistency checks compare the depth observations of the same 3D point across multiple views and discard geometrically inconsistent estimates. This helps remove outliers and reduce noise in the depth maps, improving the quality of the final reconstruction.
