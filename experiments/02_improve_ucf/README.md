# Experiment 2 · Improve UCF

This experiment tests three changes to the reproduced UCF model: match real and fake crops from the same source video, add a ranking loss during training, and learn which face regions to pool in the common head. The final variant uses an adaptive gate to mix global and regional features per image.

| Run | Cross-reconstruction pairs | Common head |
|---|---|---|
| A | Shuffled across videos | Global average pooling |
| B | Same source video | Global average pooling |
| C | Same source video | Global average pooling and pair ranking |
| D | Same source video | Spatial pooling and pair ranking |
| E | Same source video | Gated spatial pooling and pair ranking |

The plan uses the same FF++ c23 crops, batches and augmentations for six epochs per setting. FF++ validation selects each checkpoint. On the external tests, D minus C estimates the pooling effect, while E minus D estimates the gate's contribution.

[The pooling and ranking prototype](pair_rank_pooling.py) defines the proposed head components. The adaptive gate, training integration and A–E runs are planned. No Experiment 2 AUC or trained checkpoint is available. The target is **78.64–80.64%** mean frame AUC, compared with the reproduced **75.64%** and the released checkpoint's **77.47%** on the same test crops. [Design and architecture diagram](../../documents/report/ucf_experiment2_design.tex)
