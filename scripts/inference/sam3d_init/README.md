# SAM3D first-frame initialization

The thesis SAM3D initialization experiment is run end to end with
[`sh/infer_sam3d_first_frame.sh`](../../../sh/infer_sam3d_first_frame.sh).
The scripts in this directory are the stages called by that launcher:

1. `build_humoto_sam3d_manifest.py` selects first-frame RGB and object masks.
2. `run_sam3d_inference.py` runs SAM 3D Objects and saves per-object meshes,
   poses, and point maps.
3. `assemble_sam3d_first_frame_scene.py` applies the predicted poses and
   combines the objects into one scene.
4. `prepare_sam3d_triposg_conditioning.py` converts and encodes the scene into
   TripoSG latents for COM4D conditioning.
5. `render_sam3d_first_frame_prediction_gifs.py` renders the saved COM4D
   sequence and input comparison GIFs.

The separate SAM3D preview-view renderer and alignment-comparison tool were
removed. They were optional diagnostics in the generic SAM3D audit path and
were disabled by the thesis launcher; they are not needed to reproduce the
reported initialization comparison. The main launcher uses the `internal_raw`
variant with seed 42, then runs the selected COM4D checkpoints.
