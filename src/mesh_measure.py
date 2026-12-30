"""Take tape-style measurements from an Anny body standing in its rest pose.

The definitions below are this project's own. They are not guaranteed to match
a tailor's, and have not been checked against real tape measurements.
"""
import numpy as np
import torch
from anny.anthropometry import BASE_MESH_WAIST_VERTICES
from scipy.spatial import ConvexHull

# Body parts a torso tape would not go around
ARM_HEAD_BONES = ("upperarm", "lowerarm", "wrist", "finger", "metacarpal",
                  "neck", "head")


class MeshMeasurer:
    def __init__(self, body_model):
        self.body = body_model
        self.labels = body_model.bone_labels

        faces = body_model.faces.cpu().numpy()
        if faces.shape[1] == 4:
            faces = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])

        # Keep only triangles whose vertices are mainly driven by torso/leg bones
        weights = body_model.vertex_bone_weights.cpu().numpy()
        indices = body_model.vertex_bone_indices.cpu().numpy()
        main_bone = indices[np.arange(len(indices)), weights.argmax(axis=1)]
        excluded = np.array([name.startswith(ARM_HEAD_BONES) for name in self.labels])
        keep = ~excluded[main_bone]
        self.torso_faces = faces[keep[faces].all(axis=1)]

        base = body_model.base_mesh_vertex_indices.cpu().numpy().tolist()
        self.waist_ids = [base.index(i) for i in BASE_MESH_WAIST_VERTICES]

    def _girth(self, vertices, z):
        """Length of a tape pulled round the horizontal slice at height z."""
        tri = vertices[self.torso_faces]                      # (F, 3, 3)
        a, b = tri, np.roll(tri, -1, axis=1)                  # the three edges
        crosses = (a[..., 2] - z) * (b[..., 2] - z) < 0
        a, b = a[crosses], b[crosses]
        if len(a) < 3:
            return 0.0
        t = (z - a[:, 2]) / (b[:, 2] - a[:, 2])
        points = a[:, :2] + t[:, None] * (b[:, :2] - a[:, :2])
        return float(ConvexHull(points).area)                 # 2-D "area" = perimeter

    def __call__(self, phenotypes: dict) -> dict:
        """Return measurements in cm for the given Anny phenotype values."""
        identity = torch.eye(4)[None, None].repeat(1, self.body.bone_count, 1, 1)
        with torch.no_grad():
            out = self.body(pose_parameters=identity, phenotype_kwargs=phenotypes)
        vertices = out["rest_vertices"][0].cpu().numpy().astype(np.float64)
        joints = out["rest_bone_poses"][0][:, :3, 3].cpu().numpy().astype(np.float64)

        def joint(name):
            return joints[self.labels.index(name)]

        def chain(*names):
            return sum(np.linalg.norm(joint(a) - joint(b)) for a, b in zip(names, names[1:]))

        hip_z = (joint("upperleg01.L")[2] + joint("upperleg01.R")[2]) / 2
        shoulder_z = (joint("upperarm01.L")[2] + joint("upperarm01.R")[2]) / 2
        span = shoulder_z - hip_z

        def widest(low, high):
            levels = np.linspace(hip_z + low * span, hip_z + high * span, 25)
            return max(self._girth(vertices, z) for z in levels)

        waist = vertices[self.waist_ids]
        metres = {
            "shoulder_cm": chain("upperarm01.L", "upperarm01.R"),
            "chest_cm": widest(0.55, 0.80),
            "waist_cm": np.linalg.norm(waist - np.roll(waist, 1, axis=0), axis=1).sum(),
            "hip_cm": widest(-0.20, 0.20),
            "torso_cm": span,
            "left_leg_cm": chain("upperleg01.L", "lowerleg01.L", "foot.L"),
            "right_leg_cm": chain("upperleg01.R", "lowerleg01.R", "foot.R"),
            "left_arm_cm": chain("upperarm01.L", "lowerarm01.L", "wrist.L"),
            "right_arm_cm": chain("upperarm01.R", "lowerarm01.R", "wrist.R"),
            "height_cm": vertices[:, 2].max() - vertices[:, 2].min(),
        }
        return {name: float(value) * 100 for name, value in metres.items()}
