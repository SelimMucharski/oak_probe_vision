import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

TAU = 2 * math.pi


def new_collection(name, exclude=True):
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    if exclude:
        bpy.context.view_layer.layer_collection.children[col.name].exclude = True
    return col


def mesh_object(name, verts, faces, collection, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    me.update()
    if smooth:
        me.shade_smooth()
    ob = bpy.data.objects.new(name, me)
    collection.objects.link(ob)
    return ob


def nodes_of(mat):
    mat.use_nodes = True
    return mat.node_tree.nodes, mat.node_tree.links


def per_instance_ramp(nodes, links, colors, positions=None):
    info = nodes.new("ShaderNodeObjectInfo")
    ramp = nodes.new("ShaderNodeValToRGB")
    els = ramp.color_ramp.elements
    positions = positions or np.linspace(0, 1, len(colors))
    while len(els) < len(colors):
        els.new(0.5)
    for e, c, p in zip(els, colors, positions):
        e.position, e.color = float(p), (*c, 1)
    links.new(info.outputs["Random"], ramp.inputs["Fac"])
    return ramp, info


def add_translucency(nodes, links, mat_out, bsdf, color_socket, amount):
    tr = nodes.new("ShaderNodeBsdfTranslucent")
    links.new(color_socket, tr.inputs["Color"])
    mix = nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = amount
    links.new(bsdf.outputs["BSDF"], mix.inputs[1])
    links.new(tr.outputs["BSDF"], mix.inputs[2])
    links.new(mix.outputs["Shader"], mat_out.inputs["Surface"])


def grass_blade(name, rng, collection):
    h = rng.uniform(0.025, 0.07)
    w = rng.uniform(0.003, 0.006)
    bend = rng.uniform(0.0, 0.5) * h
    n = 6
    verts, faces = [], []
    for i in range(n + 1):
        t = i / n
        x = bend * t ** 2
        half = w * (1 - t) ** 0.7 / 2 + 1e-4
        verts += [(x, -half, h * t), (x, half, h * t)]
        if i:
            a = 2 * (i - 1)
            faces.append((a, a + 1, a + 3, a + 2))
    return mesh_object(name, verts, faces, collection)


def leaf(name, rng, collection):
    kind = rng.integers(3)
    n_len, n_w = 14, 5
    width = {0: 0.45, 1: 0.25, 2: 0.6}[kind] * rng.uniform(0.8, 1.2)
    curl = rng.uniform(-0.15, 0.25)
    twist = rng.uniform(-0.08, 0.08)
    verts, faces = [], []
    for i in range(n_len + 1):
        t = i / n_len
        prof = math.sin(math.pi * t) ** (0.8 if kind != 1 else 1.3) * (1 - 0.3 * t)
        if kind == 2:
            prof *= 0.75 + 0.25 * math.cos(6 * math.pi * t)
        for j in range(n_w + 1):
            s = j / n_w * 2 - 1
            x, y = t - 0.5, s * width * prof / 2
            z = curl * s * s * width + twist * s * t + 0.05 * rng.normal() * abs(s) * prof
            verts.append((x, y, z * 0.5))
            if i and j:
                a = (i - 1) * (n_w + 1) + j - 1
                faces.append((a, a + 1, a + n_w + 2, a + n_w + 1))
    return mesh_object(name, verts, faces, collection)


def bark_chunk(name, rng, collection):
    k = rng.integers(7, 13)
    ang = np.sort(rng.uniform(0, TAU, k))
    r = rng.uniform(0.3, 0.55, k)
    sx, sy = 1.0, rng.uniform(0.35, 0.8)
    th = rng.uniform(0.06, 0.15)
    top = [(math.cos(a) * rr * sx, math.sin(a) * rr * sy, th * rng.uniform(0.7, 1.0)) for a, rr in zip(ang, r)]
    bot = [(x, y, 0.0) for x, y, _ in top]
    verts = top + bot + [(0, 0, th * 1.05)]
    c = len(verts) - 1
    faces = [(i, (i + 1) % k, c) for i in range(k)]
    faces += [(i, k + i, k + (i + 1) % k, (i + 1) % k) for i in range(k)]
    faces.append(tuple(range(2 * k - 1, k - 1, -1)))
    return mesh_object(name, verts, faces, collection, smooth=False)


def pebble(name, rng, collection):
    me = bpy.data.meshes.new(name)
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.5)
    sq = np.array([1.0, rng.uniform(0.6, 1.0), rng.uniform(0.35, 0.7)])
    off = rng.normal(0, 1, 3)
    for v in bm.verts:
        p = np.array(v.co)
        d = 1 + 0.12 * math.sin(3 * p[0] + off[0]) * math.cos(3 * p[1] + off[1]) + 0.05 * rng.normal()
        v.co = Vector(p * sq * d)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    zmin = min(v.co.z for v in me.vertices)
    me.transform(Matrix.Translation((0, 0, -zmin * 0.85)))
    ob = bpy.data.objects.new(name, me)
    collection.objects.link(ob)
    return ob


def stick(name, rng, collection):
    L = rng.uniform(0.1, 0.3)
    r0 = rng.uniform(0.002, 0.006)
    bend = rng.uniform(-0.1, 0.1) * L
    n, m = 10, 6
    verts, faces = [], []
    for i in range(n + 1):
        t = i / n
        cx, cy = (t - 0.5) * L, bend * (4 * t * (1 - t))
        r = r0 * (1 - 0.4 * t)
        for j in range(m):
            a = TAU * j / m
            verts.append((cx, cy + r * math.cos(a), r * (1 + math.sin(a))))
            if i:
                b = (i - 1) * m
                faces.append((b + j, b + (j + 1) % m, b + m + (j + 1) % m, b + m + j))
    return mesh_object(name, verts, faces, collection)


def grass_material():
    mat = bpy.data.materials.new("grass_blade")
    nodes, links = nodes_of(mat)
    bsdf, out = nodes["Principled BSDF"], nodes["Material Output"]
    ramp, _ = per_instance_ramp(nodes, links, [
        (0.07, 0.18, 0.03), (0.10, 0.25, 0.04), (0.14, 0.28, 0.05), (0.09, 0.19, 0.05),
        (0.35, 0.30, 0.12), (0.45, 0.38, 0.18)],
        [0.0, 0.25, 0.45, 0.7, 0.85, 1.0])
    mat["dry_ramp"] = ramp.name
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.55
    add_translucency(nodes, links, out, bsdf, ramp.outputs["Color"], 0.25)
    return mat


def leaf_material():
    mat = bpy.data.materials.new("autumn_leaf")
    nodes, links = nodes_of(mat)
    bsdf, out = nodes["Principled BSDF"], nodes["Material Output"]
    ramp, _ = per_instance_ramp(nodes, links, [
        (0.45, 0.33, 0.04), (0.55, 0.40, 0.06), (0.40, 0.20, 0.04), (0.20, 0.10, 0.03),
        (0.30, 0.22, 0.10), (0.12, 0.08, 0.03), (0.25, 0.30, 0.05)])
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 18
    mix = nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs["Fac"].default_value = 0.35
    links.new(ramp.outputs["Color"], mix.inputs["Color1"])
    links.new(noise.outputs["Fac"], mix.inputs["Color2"])
    links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.7
    add_translucency(nodes, links, out, bsdf, mix.outputs["Color"], 0.2)
    return mat


def image_node(nodes, path, colorspace):
    t = nodes.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(str(path), check_existing=True)
    t.image.colorspace_settings.name = colorspace
    return t


def pbr_material(name, entry, root, scale=1.0, box=False, value=1.0, hue_shift=0.0):
    mat = bpy.data.materials.new(name)
    nodes, links = nodes_of(mat)
    bsdf = nodes["Principled BSDF"]
    tc, mp = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale, scale, scale)
    mp.inputs["Rotation"].default_value = (0, 0, np.random.uniform(0, TAU))
    links.new(tc.outputs["Object" if box else "UV"], mp.inputs["Vector"])

    def tex(key, cs):
        t = image_node(nodes, Path(root) / entry[key], cs)
        if box:
            t.projection, t.projection_blend = "BOX", 0.2
        links.new(mp.outputs["Vector"], t.inputs["Vector"])
        return t

    diff = tex("diff", "sRGB")
    hsv = nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Hue"].default_value = 0.5 + hue_shift
    hsv.inputs["Value"].default_value = value
    links.new(diff.outputs["Color"], hsv.inputs["Color"])
    links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])
    if "rough" in entry:
        rmax = nodes.new("ShaderNodeMath")
        rmax.operation = "MAXIMUM"
        rmax.inputs[1].default_value = 0.35
        links.new(tex("rough", "Non-Color").outputs["Color"], rmax.inputs[0])
        links.new(rmax.outputs["Value"], bsdf.inputs["Roughness"])
    normal_in = bsdf.inputs["Normal"]
    if "disp" in entry:
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.6
        bump.inputs["Distance"].default_value = 0.02 / max(scale, 1e-3)
        links.new(tex("disp", "Non-Color").outputs["Color"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], normal_in)
        normal_in = bump.inputs["Normal"]
    if "nor_gl" in entry:
        nm = nodes.new("ShaderNodeNormalMap")
        links.new(tex("nor_gl", "Non-Color").outputs["Color"], nm.inputs["Color"])
        links.new(nm.outputs["Normal"], normal_in)
    mat["value_node"] = hsv.name
    return mat


def simple_material(name, color, roughness=0.6, metallic=0.0, noise=0.0, noise_scale=40.0):
    mat = bpy.data.materials.new(name)
    nodes, links = nodes_of(mat)
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if noise > 0:
        nz = nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = noise_scale
        mix = nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        mix.inputs["Fac"].default_value = noise
        mix.inputs["Color1"].default_value = (*color, 1)
        links.new(nz.outputs["Fac"], mix.inputs["Color2"])
        links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (*color, 1)
    return mat


def pebble_material():
    mat = bpy.data.materials.new("pebble")
    nodes, links = nodes_of(mat)
    bsdf = nodes["Principled BSDF"]
    ramp, _ = per_instance_ramp(nodes, links, [
        (0.20, 0.20, 0.19), (0.30, 0.29, 0.28), (0.14, 0.13, 0.12), (0.36, 0.35, 0.33),
        (0.24, 0.21, 0.18), (0.10, 0.10, 0.10)])
    nz = nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 60
    mix = nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs["Fac"].default_value = 0.4
    links.new(ramp.outputs["Color"], mix.inputs["Color1"])
    links.new(nz.outputs["Fac"], mix.inputs["Color2"])
    links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.75
    return mat


def bark_chunk_material(bark_entry, root):
    if bark_entry:
        mat = pbr_material("bark_chunk", bark_entry, root, scale=6.0, box=True)
    else:
        mat = simple_material("bark_chunk", (0.18, 0.11, 0.07), 0.8, noise=0.5, noise_scale=25)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes["Principled BSDF"]
    src = bsdf.inputs["Base Color"].links[0].from_socket if bsdf.inputs["Base Color"].links else None
    ramp, _ = per_instance_ramp(nodes, links, [(0.9, 0.75, 0.65), (0.75, 0.75, 0.75), (1.0, 0.85, 0.7),
                                               (0.6, 0.55, 0.5)])
    mix = nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs["Fac"].default_value = 1.0
    if src is not None:
        links.new(src, mix.inputs["Color1"])
    links.new(ramp.outputs["Color"], mix.inputs["Color2"])
    links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


SCATTER_INPUTS = [
    ("Collection", "NodeSocketCollection", None),
    ("Density", "NodeSocketFloat", 100.0),
    ("Seed", "NodeSocketInt", 0),
    ("Scale Min", "NodeSocketFloat", 1.0),
    ("Scale Max", "NodeSocketFloat", 1.0),
    ("Tilt", "NodeSocketFloat", 0.2),
    ("Center", "NodeSocketVector", (0.0, 0.0, 0.0)),
    ("Radius Full", "NodeSocketFloat", 1.0),
    ("Radius Zero", "NodeSocketFloat", 2.0),
    ("Z Offset", "NodeSocketFloat", 0.0),
    ("Z Jitter", "NodeSocketFloat", 0.0),
]


def scatter_node_group():
    ng = bpy.data.node_groups.new("scatter", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    for name, typ, default in SCATTER_INPUTS:
        s = ng.interface.new_socket(name, in_out="INPUT", socket_type=typ)
        if default is not None:
            s.default_value = default
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")

    dist = N.new("GeometryNodeDistributePointsOnFaces")
    dist.distribute_method = "RANDOM"
    L.new(gi.outputs["Geometry"], dist.inputs["Mesh"])
    L.new(gi.outputs["Density"], dist.inputs["Density"])
    L.new(gi.outputs["Seed"], dist.inputs["Seed"])

    pos = N.new("GeometryNodeInputPosition")
    d = N.new("ShaderNodeVectorMath")
    d.operation = "DISTANCE"
    L.new(pos.outputs["Position"], d.inputs[0])
    L.new(gi.outputs["Center"], d.inputs[1])
    fall = N.new("ShaderNodeMapRange")
    fall.inputs["To Min"].default_value, fall.inputs["To Max"].default_value = 1.0, 0.0
    L.new(d.outputs["Value"], fall.inputs["Value"])
    L.new(gi.outputs["Radius Full"], fall.inputs["From Min"])
    L.new(gi.outputs["Radius Zero"], fall.inputs["From Max"])
    keep = N.new("FunctionNodeRandomValue")
    keep.data_type = "BOOLEAN"
    L.new(fall.outputs["Result"], keep.inputs["Probability"])
    seed1 = N.new("ShaderNodeMath")
    seed1.operation = "ADD"
    seed1.inputs[1].default_value = 17
    L.new(gi.outputs["Seed"], seed1.inputs[0])
    L.new(seed1.outputs["Value"], keep.inputs["Seed"])
    notk = N.new("FunctionNodeBooleanMath")
    notk.operation = "NOT"
    L.new(keep.outputs[3], notk.inputs[0])
    dele = N.new("GeometryNodeDeleteGeometry")
    dele.domain = "POINT"
    L.new(dist.outputs["Points"], dele.inputs["Geometry"])
    L.new(notk.outputs[0], dele.inputs["Selection"])

    zj = N.new("FunctionNodeRandomValue")
    zj.data_type = "FLOAT"
    L.new(gi.outputs["Z Jitter"], zj.inputs[3])
    zsum = N.new("ShaderNodeMath")
    L.new(zj.outputs[1], zsum.inputs[0])
    L.new(gi.outputs["Z Offset"], zsum.inputs[1])
    off = N.new("ShaderNodeCombineXYZ")
    L.new(zsum.outputs["Value"], off.inputs["Z"])
    sp = N.new("GeometryNodeSetPosition")
    L.new(dele.outputs["Geometry"], sp.inputs["Geometry"])
    L.new(off.outputs["Vector"], sp.inputs["Offset"])

    col = N.new("GeometryNodeCollectionInfo")
    col.transform_space = "ORIGINAL"
    col.inputs["Separate Children"].default_value = True
    col.inputs["Reset Children"].default_value = True
    L.new(gi.outputs["Collection"], col.inputs["Collection"])

    neg = N.new("ShaderNodeMath")
    neg.operation = "MULTIPLY"
    neg.inputs[1].default_value = -1.0
    L.new(gi.outputs["Tilt"], neg.inputs[0])
    rmin, rmax = N.new("ShaderNodeCombineXYZ"), N.new("ShaderNodeCombineXYZ")
    L.new(neg.outputs["Value"], rmin.inputs["X"])
    L.new(neg.outputs["Value"], rmin.inputs["Y"])
    L.new(gi.outputs["Tilt"], rmax.inputs["X"])
    L.new(gi.outputs["Tilt"], rmax.inputs["Y"])
    rmax.inputs["Z"].default_value = TAU
    rot = N.new("FunctionNodeRandomValue")
    rot.data_type = "FLOAT_VECTOR"
    L.new(rmin.outputs["Vector"], rot.inputs[0])
    L.new(rmax.outputs["Vector"], rot.inputs[1])
    e2r = N.new("FunctionNodeEulerToRotation")
    L.new(rot.outputs[0], e2r.inputs["Euler"])

    sc = N.new("FunctionNodeRandomValue")
    sc.data_type = "FLOAT"
    L.new(gi.outputs["Scale Min"], sc.inputs[2])
    L.new(gi.outputs["Scale Max"], sc.inputs[3])
    idx = N.new("FunctionNodeRandomValue")
    idx.data_type = "INT"
    idx.inputs[5].default_value = 100000

    inst = N.new("GeometryNodeInstanceOnPoints")
    inst.inputs["Pick Instance"].default_value = True
    L.new(sp.outputs["Geometry"], inst.inputs["Points"])
    L.new(col.outputs["Instances"], inst.inputs["Instance"])
    L.new(idx.outputs[2], inst.inputs["Instance Index"])
    L.new(e2r.outputs["Rotation"], inst.inputs["Rotation"])
    L.new(sc.outputs[1], inst.inputs["Scale"])
    L.new(inst.outputs["Instances"], go.inputs["Geometry"])
    return ng


class ScatterLayer:
    def __init__(self, name, node_group, collection, size):
        me = bpy.data.meshes.new(name)
        h = size / 2
        me.from_pydata([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [], [(0, 1, 2, 3)])
        self.obj = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(self.obj)
        self.mod = self.obj.modifiers.new(name, "NODES")
        self.mod.node_group = node_group
        self.ids = {it.name: it.identifier for it in node_group.interface.items_tree
                    if it.item_type == "SOCKET" and it.in_out == "INPUT"}
        self.set(Collection=collection, Density=0.0)

    def set(self, **kw):
        for k, v in kw.items():
            key = self.ids[k.replace("_", " ")]
            self.mod[key] = tuple(v) if isinstance(v, (list, tuple, np.ndarray)) else v
        self.obj.update_tag()

    def place(self, center_xy):
        self.obj.location = (center_xy[0], center_xy[1], 0.0)


def import_models(paths, collection):
    objs = []
    for p in paths:
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(p))
        new = [o for o in bpy.data.objects if o not in before]
        for o in new:
            for c in list(o.users_collection):
                c.objects.unlink(o)
            collection.objects.link(o)
        for o in new:
            if o.type != "MESH":
                continue
            mw = o.matrix_world.copy()
            o.parent = None
            o.data = o.data.copy()
            o.data.transform(mw)
            o.matrix_world = Matrix.Identity(4)
            co = np.array([v.co for v in o.data.vertices])
            pivot = Vector((*(co[:, :2].min(0) + co[:, :2].max(0)) / 2, co[:, 2].min()))
            o.data.transform(Matrix.Translation(-pivot))
            size = float((co.max(0) - co.min(0)).max())
            if size > 0:
                o.data.transform(Matrix.Scale(1.0 / size, 4))
            objs.append(o)
        for o in new:
            if o.type != "MESH":
                bpy.data.objects.remove(o, do_unlink=True)
    return objs
