# Data, splits and attribution

## Included files

| Path | Contents |
| --- | --- |
| [splits/](splits/) | The fixed 13 pilot and 20 evaluation clip IDs, the earlier SAM pilot list, and the 24 training and 8 validation simulation clip IDs |
| [replay/appearance/](replay/appearance/) | Cached DINOv2 cosine similarities and SAM region support for the three trackers on 33 clips |
| [replay/consensus/](replay/consensus/) | The three main tracker predictions and benchmark annotations for all 33 project clips |
| [replay/baseline/](replay/baseline/) | CoTracker3 tracks and confidence, resized annotation arrays, and query frame indices for all 33 project clips |
| [replay/candidates/](replay/candidates/) | DINOv2 proposal coordinates, reverse-cost information, and CoTracker3 trajectories for the selected candidates |
| [replay/masks/](replay/masks/) | Sampled SAM 2.1 regions on the DINOv2 patch grid |
| [replay/offline/](replay/offline/) | CoTracker3 offline tracks and visibility probabilities for the 20 evaluation clips |
| [replay/pips/](replay/pips/) | PIPs tracks and visibility probabilities for the 20 evaluation clips |
| [plot-data/](plot-data/) | Editable numeric sources for the presentation plots |

Use `numpy.load(path, allow_pickle=False)` to read the numeric archives. The consensus, baseline, candidate and mask folders cover the 33 pilot and evaluation clips. The offline CoTracker3 and PIPs folders use the evaluation list. `T` is the number of retained video frames, `N` the number of valid point tracks, and `E` the number of attempted recovery intervals. Coordinates are floating-point `(x, y)` positions. Consensus archives already use 256 × 256 evaluation coordinates. Other tracks use the 384 × 512 working coordinates of the earlier pipeline.

| Archive | Main fields |
| --- | --- |
| Image evidence | `appearance` and `sam_support` have shape `[3, T, N]` in consensus tracker order. SAM support is +1 inside, −1 outside and 0 when unavailable. |
| Consensus | `models` lists the trackers, `tracks` has shape `[3, T, N, 2]`, and `confidence` has shape `[3, T, N]`. Labels use `gt`, `visible` and `query_frames`. |
| Baseline | `base` and `gt` have shape `[T, N, 2]. `vis` and `visible` have shape `[T, N]. `query_frames` has shape `[N] |
| Offline CoTracker3 and PIPs | `tracks` has shape `[T, N, 2]` and `visibility_prob` has shape `[T, N]` |
| Candidate | `events` lists `(point, start, end)`. `*_tracks` has shape `[T, E, 2]. `*_vis` has shape `[T, E]. `*_cycle` and `*_t` are per event |
| SAM mask | `indices` lists `(frame, point)`. `regions` stores one Boolean 28 × 37 grid per listed pair |

The candidate archive is empty for a clip without a recovery interval. The prefix `global` indicates full-image search, `sam` indicates restricted search, and `sam_fill` includes the short verified backward fill. Replay baseline archives contain the subset of cached fields needed by the final scorer. Earlier feature-training scripts use caches rebuilt from RGB videos.

## Source data

- **Ai2 RoboTrack-Bench** provides manually annotated trajectories. This project uses revision `e2553502951f3844a05e11bc217843844fc3d5ed`. This repository adapts selected annotations by filtering invalid or once-visible tracks, truncating to decoded video length, and rescaling coordinates. The annotation database is attributed to Vincent Shao, Max Argus, Winson Han, Eli VanderBilt, Carissa Schoenick, Ali Farhadi, Ranjay Krishna, Zhongzheng Ren, and Jae Sung Park, *RoboTrack: Point Tracking for Real-World Robotic Manipulation* (2026). The annotations and their adapted arrays are provided under ODC Attribution 1.0. [Dataset and source terms](https://huggingface.co/datasets/allenai/RoboTrack-Bench/tree/e2553502951f3844a05e11bc217843844fc3d5ed) · [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/) · [Paper](https://arxiv.org/abs/2611.35306)
- **Ai2 RoboTrack-15M** provides the synthetic videos and point tracks for earlier comparative training. The download script uses revision `b2d8d2417b70c4ed87e76c8d7e682e491548dbb7` and the subset uses 12 training houses and four validation houses. The dataset is licensed under ODC Attribution 1.0. [Simulation dataset and attribution](https://huggingface.co/datasets/allenai/RoboTrack-15M/tree/b2d8d2417b70c4ed87e76c8d7e682e491548dbb7)

RGB videos and pretrained weights are fetched through the commands in the [project README](../README.md). The benchmark videos retain their source terms. The larger 265-video study uses the public-video subset distributed with RoboTrack-Bench. The separately acquired Ego-Exo4D videos are outside that split. [Benchmark video terms](https://huggingface.co/datasets/allenai/RoboTrack-Bench#license)

The three consensus inputs come from [CoTracker3](https://github.com/facebookresearch/co-tracker), [RoboTracker](https://huggingface.co/allenai/RoboTracker) and [RoboTracker-Warp](https://huggingface.co/allenai/RoboTracker-Warp). RoboTracker-Warp uses the [CoWTracker code](https://github.com/facebookresearch/cowtracker) and CC BY-NC 4.0 weights as described in the [upstream model license](https://github.com/allenai/robotrack/blob/a731bd9f1fe4fe742929cf14c7b58300c19899c3/README.md#7-license).
