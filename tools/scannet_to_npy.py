#!/usr/bin/env python3
"""把 ScanNet v2 原始场景（ply + segs.json + aggregation.json）转成逐场景 npy。

产物与 PointNet++ 官方 scannet/preprocessing/collect_scannet_scenes.py 一致：
每个场景一个 (num_points, 8) 的 float32 数组，列为 x, y, z, r, g, b, instance, semantic。
"""
import json, os, struct, sys, time
import numpy as np

RAW = "/root/MyNets/data/scannet_v2_raw"
OUT = "/root/MyNets/data/scannet_scenes_npy"
LOG = "/root/MyNets/data/_npy.log"

LABEL_NAMES = [
    "unannotated", "wall", "floor", "chair", "table", "desk", "bed", "bookshelf",
    "sofa", "sink", "bathtub", "toilet", "curtain", "counter", "door", "window",
    "shower curtain", "refridgerator", "picture", "cabinet", "otherfurniture",
]

def log(msg):
    line = time.strftime("%H:%M:%S ") + str(msg)
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def load_label_map(path):
    """raw_category -> 21 类之一。"""
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        raw_i = header.index("raw_category")
        nyu_i = header.index("nyu40class") if "nyu40class" in header else header.index("nyu40name")
        mapping = {}
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= max(raw_i, nyu_i):
                continue
            name = parts[nyu_i]
            mapping[parts[raw_i]] = name if name in LABEL_NAMES else "unannotated"
    return mapping

def read_ply_xyzrgb(path):
    """读 binary_little_endian 的 ply，返回 (N, 6) 的 xyz + rgb。"""
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError("ply 头不完整: %s" % path)
            text = line.decode("ascii", "replace").strip()
            header.append(text)
            if text == "end_header":
                break
        if "format binary_little_endian 1.0" not in header:
            raise ValueError("仅支持 binary_little_endian: %s" % path)
        count = None
        props = []
        mode = None
        for line in header:
            if line.startswith("element vertex"):
                count = int(line.split()[-1])
                mode = "vertex"
            elif line.startswith("element "):
                mode = None
            elif line.startswith("property") and mode == "vertex":
                parts = line.split()
                props.append((parts[1], parts[2]))
        if count is None:
            raise ValueError("缺少 vertex 元素: %s" % path)
        fmt = {"float": "f4", "double": "f8", "uchar": "u1", "uint8": "u1", "int": "i4", "short": "i2"}
        dtype = np.dtype([(name, "<" + fmt[typ]) for typ, name in props])
        buf = f.read(dtype.itemsize * count)
        if len(buf) < dtype.itemsize * count:
            raise ValueError("顶点数据被截断: %s" % path)
        arr = np.frombuffer(buf, dtype=dtype, count=count)
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32)
    if "red" in arr.dtype.names:
        rgb = np.stack([arr["red"], arr["green"], arr["blue"]], axis=1).astype(np.float32)
    else:
        rgb = np.zeros_like(xyz)
    return np.concatenate([xyz, rgb], axis=1)

def convert(scene, label_map):
    folder = os.path.join(RAW, scene)
    with open(os.path.join(folder, scene + "_vh_clean_2.0.010000.segs.json")) as f:
        seg = json.load(f)["segIndices"]
    points = read_ply_xyzrgb(os.path.join(folder, scene + "_vh_clean_2.ply"))
    if len(seg) != len(points):
        raise ValueError("segs %d 与顶点 %d 数量不一致" % (len(seg), len(points)))

    segid_to_pointid = {}
    for i, sid in enumerate(seg):
        segid_to_pointid.setdefault(sid, []).append(i)

    with open(os.path.join(folder, scene + ".aggregation.json")) as f:
        groups = json.load(f)["segGroups"]

    pts_batches, inst_batches, sem_batches = [], [], []
    for index, group in enumerate(groups):
        pointids = []
        for segid in group["segments"]:
            pointids += segid_to_pointid.get(segid, [])
        if not pointids:
            continue
        pts_batches.append(points[np.asarray(pointids)])
        inst_batches.append(np.full((len(pointids), 1), index, dtype=np.float32))
        name = group.get("label", "")
        sem = LABEL_NAMES.index(label_map.get(name, "unannotated"))
        sem_batches.append(np.full((len(pointids), 1), sem, dtype=np.float32))
    if not pts_batches:
        raise ValueError("该场景没有可用实例")
    data = np.concatenate(
        [np.concatenate(pts_batches), np.concatenate(inst_batches), np.concatenate(sem_batches)], axis=1
    ).astype(np.float32)
    np.save(os.path.join(OUT, scene + ".npy"), data)
    return data.shape

def main():
    os.makedirs(OUT, exist_ok=True)
    label_map = load_label_map(os.path.join(RAW, "scannetv2-labels.combined.tsv"))
    scenes = sorted(d for d in os.listdir(RAW) if os.path.isdir(os.path.join(RAW, d)))
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    if limit:
        scenes = scenes[:limit]
    log("=== 开始 场景数=%d 映射类别数=%d ===" % (len(scenes), len(label_map)))
    done = failed = 0
    total_points = 0
    t0 = time.time()
    for i, scene in enumerate(scenes, 1):
        try:
            shape = convert(scene, label_map)
            done += 1
            total_points += shape[0]
        except Exception as exc:
            failed += 1
            if failed <= 10:
                log("FAIL %s :: %s" % (scene, exc))
        if i % 100 == 0 or i == len(scenes):
            log("进度 %d/%d 成功=%d 失败=%d 累计点=%.1fM 用时=%.0fs" %
                (i, len(scenes), done, failed, total_points / 1e6, time.time() - t0))
    size = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT))
    log("=== 完成 成功=%d 失败=%d 体积=%.2f GB 用时=%.0fs ===" %
        (done, failed, size / 1e9, time.time() - t0))
    open("/root/MyNets/data/_npy.DONE", "w").write("done=%d failed=%d\n" % (done, failed))

if __name__ == "__main__":
    main()

