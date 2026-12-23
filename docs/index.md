---
template: home.html
title: GraspPanda
hide: [navigation, toc]
---

<section class="gp-band gp-band--stages" markdown>

## [Detector stages](slots/index.md)

<div class="gp-stages" markdown>

[![](assets/home/stage-cloud-light.webp#only-light){ loading=lazy width=640 height=512 }![](assets/home/stage-cloud-dark.webp#only-dark){ loading=lazy width=640 height=512 }<b>Point cloud</b><span>The scene encoder reads the points of the depth image.</span>](slots/scene_encoders.md)

[![](assets/home/stage-graspness-light.webp#only-light){ loading=lazy width=640 height=512 }![](assets/home/stage-graspness-dark.webp#only-dark){ loading=lazy width=640 height=512 }<b>Graspness</b><span>The network predicts a graspness score for each point. Orange is high.</span>](slots/proposal.md)

[![](assets/home/stage-seeds-light.webp#only-light){ loading=lazy width=640 height=512 }![](assets/home/stage-seeds-dark.webp#only-dark){ loading=lazy width=640 height=512 }<b>Seeds</b><span>The proposal keeps 1024 points of high graspness.</span>](slots/proposal.md)

[![](assets/home/stage-views-light.webp#only-light){ loading=lazy width=640 height=512 }![](assets/home/stage-views-dark.webp#only-dark){ loading=lazy width=640 height=512 }<b>Approach</b><span>The view stage selects one approach direction per seed. The picture shows 90 seeds.</span>](slots/view.md)

[![](assets/home/stage-grasps-light.webp#only-light){ loading=lazy width=640 height=512 }![](assets/home/stage-grasps-dark.webp#only-dark){ loading=lazy width=640 height=512 }<b>Grasps</b><span>The head predicts angle, depth, width and score. The picture shows the highest-ranked grasp per object.</span>](slots/head_loss.md)

</div>

The stages of GSNet with retrained weights on one frame of GraspNet-1Billion. Each picture links to the slot of its stage.
{ .gp-stages__note }

</section>

<section class="gp-band gp-band--families" markdown>

## [Reproductions](reproductions/index.md)

<div class="gp-families" markdown>

[![](assets/home/parallel_jaw-light.webp#only-light){ loading=lazy width=1400 height=1050 }![](assets/home/parallel_jaw-dark.webp#only-dark){ loading=lazy width=1400 height=1050 }<b>Parallel-jaw grasp detection in clutter</b><span>RNGNet on a test scene of GraspNet-1Billion, the highest-ranked grasp of each object with a grasp among the 50 ranked ones</span>](reproductions/parallel_jaw.md)

[![](assets/home/dexterous-light.webp#only-light){ loading=lazy width=1400 height=1050 }![](assets/home/dexterous-dark.webp#only-dark){ loading=lazy width=1400 height=1050 }<b>Dexterous grasping</b><span>DexGraspNet 2.0 with the LEAP hand, a selected grasp that lifts the mustard bottle in Isaac Gym</span>](reproductions/dexterous.md)

[![](assets/home/suction-light.webp#only-light){ loading=lazy width=1400 height=1050 }![](assets/home/suction-dark.webp#only-dark){ loading=lazy width=1400 height=1050 }<b>Suction grasping</b><span>Diffusion-Suction with retrained weights on a test scene of GraspNet-1Billion, points of high score at least 42 mm apart</span>](reproductions/suction.md)

[![](assets/home/grasp_generation-light.webp#only-light){ loading=lazy width=1400 height=1050 }![](assets/home/grasp_generation-dark.webp#only-dark){ loading=lazy width=1400 height=1050 }<b>Object-level grasp generation</b><span>GraspGen with the Franka gripper, collision-free grasps of a mug among the 1000 of highest confidence</span>](reproductions/grasp_generation.md)

[![](assets/home/clutter_removal-light.webp#only-light){ loading=lazy width=1400 height=1050 }![](assets/home/clutter_removal-dark.webp#only-dark){ loading=lazy width=1400 height=1050 }<b>Clutter removal in simulation</b><span>GIGA in PyBullet, the executed grasp lifts one object, and blue grippers mark the grasps on the others</span>](reproductions/clutter_removal.md)

[![](assets/home/planar_language-light.webp#only-light){ loading=lazy width=1400 height=1050 }![](assets/home/planar_language-dark.webp#only-dark){ loading=lazy width=1400 height=1050 }<b>Planar and language-conditioned grasping</b><span>CROG on a rendered scene, the grasp of highest score for the prompt “Grab the banana”</span>](reproductions/planar_language.md)

[![](assets/home/depth_restoration-light.webp#only-light){ loading=lazy width=1400 height=1050 }![](assets/home/depth_restoration-dark.webp#only-dark){ loading=lazy width=1400 height=1050 }<b>Depth restoration for transparent objects</b><span>Input scene of CDM, which predicts the depth of glass from a color image and the depth of a simulated sensor</span>](reproductions/depth_restoration.md)

</div>

</section>

<section class="gp-band gp-band--paths" markdown>

## Documentation

<div class="gp-paths" markdown>

[Installation <span>Requirements, installation from source and optional extras</span>](get_started/installation.md)

[Model zoo <span>AP of the library methods on GraspNet-1Billion and GraspClutter6D</span>](model_zoo.md)

[Reproductions <span>Scripts and result tables of published methods in seven task families</span>](reproductions/index.md)

[Components <span>Options of each slot of a detector, from scene encoders to post-processing</span>](slots/index.md)

</div>

</section>
