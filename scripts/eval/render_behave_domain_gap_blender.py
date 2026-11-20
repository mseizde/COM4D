"""Blender worker for calibrated, jointly occluded human/object RGB and IDs."""
import json
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
import numpy as np


def material(name, color, emission=False):
    result = bpy.data.materials.new(name)
    result.use_nodes = True
    nodes = result.node_tree.nodes
    nodes.clear()
    output = nodes.new('ShaderNodeOutputMaterial')
    shader = nodes.new('ShaderNodeEmission' if emission else 'ShaderNodeBsdfPrincipled')
    shader.inputs['Color' if emission else 'Base Color'].default_value = (*color, 1)
    if not emission:
        shader.inputs['Roughness'].default_value = 0.45
    result.node_tree.links.new(shader.outputs[0], output.inputs['Surface'])
    return result


def main():
    manifest_path = Path(sys.argv[sys.argv.index('--') + 1])
    spec = json.loads(manifest_path.read_text())
    root = manifest_path.parent
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.view_settings.view_transform = 'Standard'
    # Fixed, simple synthetic materials; no camera fitting or motion alteration.
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    intr = spec['intrinsics']
    width, height = intr['width'], intr['height']
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    ratio = intr['fx'] / intr['fy']
    scene.render.pixel_aspect_x = 1
    scene.render.pixel_aspect_y = ratio
    camera_data = bpy.data.cameras.new('calibrated_camera')
    camera = bpy.data.objects.new('calibrated_camera', camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera_data.type = 'PERSP'
    camera_data.sensor_fit = 'HORIZONTAL'
    camera_data.sensor_width = 36
    camera_data.lens = intr['fx'] * 36 / width
    camera_data.shift_x = (width / 2 - intr['cx']) / width
    camera_data.shift_y = (intr['cy'] - height / 2) * ratio / width
    camera_data.clip_start = 0.01
    camera_data.clip_end = 100
    bpy.context.view_layer.update()
    errors = []
    for x, y, z in [(0, 0, 3), (.3, .5, 3), (-.7, -.2, 4)]:
        uv = world_to_camera_view(scene, camera, Vector((x, -y, -z)))
        actual = np.array([uv.x * width, (1 - uv.y) * height])
        expected = np.array([intr['fx'] * x / z + intr['cx'], intr['fy'] * y / z + intr['cy']])
        errors.append(float(np.max(np.abs(actual - expected))))
    if max(errors) > 0.01:
        raise ValueError(f'Camera projection mismatch: {errors}')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs[0].default_value = (.78, .78, .78, 1)
    scene.world.node_tree.nodes['Background'].inputs[1].default_value = 1
    light_data = bpy.data.lights.new('key_light', 'AREA')
    light_data.energy = 500
    light_data.size = 4
    light = bpy.data.objects.new('key_light', light_data)
    scene.collection.objects.link(light)
    light.location = (-3, 4, 0)
    light.rotation_euler = (Vector((0, 0, -3)) - light.location).to_track_quat('-Z', 'Y').to_euler()
    rgb_materials = [material('human_blue', (.10, .35, .80)), material('object_green', (.10, .75, .25))]
    id_materials = [material('human_id', (1, 0, 0), True), material('object_id', (0, 1, 0), True)]
    objects = []
    for part in range(2):
        mesh = bpy.data.meshes.new(f'object_{part:03d}')
        obj = bpy.data.objects.new(mesh.name, mesh)
        scene.collection.objects.link(obj)
        objects.append(obj)
    for frame in spec['frames']:
        with np.load(root / f'frame_{frame:04d}.npz') as data:
            for part, prefix in enumerate(('human', 'object')):
                obj = objects[part]
                obj.data.clear_geometry()
                # Kinect/OpenCV -> Blender camera axes; keep physical scale and origin.
                vertices = data[prefix + '_vertices'] * [1, -1, -1]
                obj.data.from_pydata(vertices.tolist(), [], data[prefix + '_faces'].tolist())
                obj.data.update()
                obj.data.materials.clear()
                obj.data.materials.append(rgb_materials[part])
                for poly in obj.data.polygons:
                    poly.use_smooth = part == 0
        scene.cycles.samples = spec['render_samples']
        scene.render.filepath = str(root / f'rgb_{frame:04d}.png')
        bpy.ops.render.render(write_still=True)
        # Joint ID pass: both objects remain present and occlude one another.
        for part, obj in enumerate(objects):
            obj.data.materials.clear()
            obj.data.materials.append(id_materials[part])
        scene.cycles.samples = 1
        scene.render.filepath = str(root / f'ids_{frame:04d}.png')
        bpy.ops.render.render(write_still=True)
    (root / 'renderer_validation.json').write_text(json.dumps({
        'max_camera_projection_error_pixels': max(errors), 'joint_visibility': True,
        'engine': 'CYCLES', 'samples': spec['render_samples'], 'roughness': .45,
        'light_energy': 500, 'light_size': 4, 'world_color': [.78]*3,
        'human_color': [.10, .35, .80], 'object_color': [.10, .75, .25],
        'lens_distortion': 'Applied afterward by prepare_behave_domain_gap.py',
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
