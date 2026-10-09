import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
API = "https://api.polyhaven.com"
UA = "oak_probe_vision/1.0 (synthetic dataset generator)"

HDRI_GROUPS = {
    "overcast": ({"outdoor"}, {"overcast", "low contrast"}, {"indoor", "night"}, 30),
    "evening":  ({"outdoor"}, {"sunrise-sunset"}, {"indoor", "night"}, 15),
    "sunny":    ({"outdoor"}, {"clear", "high contrast"}, {"indoor", "night", "sunrise-sunset"}, 15),
    "night":    ({"outdoor"}, {"night"}, {"indoor"}, 8),
    "indoor":   ({"indoor"}, {"artificial light"}, {"studio"}, 6),
}

TEXTURE_GROUPS = {
    "lawn":        ["leafy_grass", "grass_path_2", "grass_path_3", "forest_ground_04",
                    "aerial_grass_rock", "brown_mud_leaves_01"],
    "mulch":       ["wood_chip_path", "wood_chips", "forest_floor", "yellow_flower_mulch"],
    "soil":        ["brown_mud_dry", "dry_ground_rocks", "forrest_ground_01", "forest_ground_05",
                    "park_dirt", "farm_soil", "dirt_floor", "mud_forest"],
    "leaves":      ["dry_decay_leaves", "forest_leaves_02", "forest_leaves_04", "leaves_forest_ground"],
    "gravel":      ["gravel_floor", "gravel_floor_02", "gravel_floor_04", "gravel_stones",
                    "rocky_gravel", "leaf_scattered_gravel", "gravel_ground_01", "bicolour_gravel"],
    "granite":     ["cobblestone_floor_01", "cobblestone_floor_02", "cobblestone_floor_03",
                    "cobblestone_floor_04", "grassy_cobblestone", "mossy_cobblestone", "square_cobblestone"],
    "herringbone": ["herringbone_pavement", "herringbone_pavement_02", "herringbone_pavement_03",
                    "herringbone_pavement_04", "herringbone_concrete_tile", "herringbone_concrete_tile_02",
                    "herringbone_brick"],
    "concrete":    ["concrete_floor_02", "brushed_concrete", "concrete_pavement", "concrete_moss"],
    "bark":        ["bark_brown_01", "bark_brown_02", "pine_bark", "bark_willow", "tree_bark_03"],
    "wood":        ["brown_planks_03", "dark_wood", "fine_grained_wood", "weathered_brown_planks"],
    "metal":       ["metal_grate_rusty", "metal_plate", "metal_plate_02"],
    "indoor":      ["diagonal_parquet", "laminate_floor_02", "wood_table_001"],
}
TEXTURE_MAPS = {"diff": "Diffuse", "nor_gl": "nor_gl", "rough": "Rough", "disp": "Displacement"}

MODEL_GROUPS = {
    "grass":    ["grass_medium_01", "grass_medium_02", "grass_bermuda_01"],
    "weeds":    ["dandelion_01", "nettle_plant", "weed_plant_02", "celandine_01", "periwinkle_plant"],
    "branches": ["dry_branches_medium_01", "dead_quiver_branch_01"],
    "bark":     ["bark_debris_01", "pine_roots"],
    "stones":   ["stone_01", "rock_moss_set_01", "rock_moss_set_02", "sand_rocks_small_01",
                 "namaqualand_stones_01"],
}


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def download(url, dst, md5=None, size=None, dry=False):
    dst = Path(dst)
    if dst.exists() and (size is None or dst.stat().st_size == size):
        return 0
    if dry:
        return size or 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if md5 and hashlib.md5(tmp.read_bytes()).hexdigest() != md5:
                raise IOError("zla suma md5")
            tmp.rename(dst)
            return dst.stat().st_size
        except Exception as e:
            print(f"   blad ({e}), proba {attempt + 2}/3")
            time.sleep(2)
    raise SystemExit(f"Nie udalo sie pobrac {url}")


def pick_hdris(all_hdris, scale):
    chosen, used = {}, set()
    by_pop = sorted(all_hdris.items(), key=lambda kv: -kv[1].get("download_count", 0))
    for group, (need, any_of, excl, limit) in HDRI_GROUPS.items():
        lst = []
        for hid, a in by_pop:
            cats = set(a.get("categories", []))
            if hid in used or not need <= cats or not cats & any_of or cats & excl:
                continue
            lst.append(hid)
            used.add(hid)
            if len(lst) >= max(1, round(limit * scale)):
                break
        chosen[group] = lst
    return chosen


def main():
    ap = argparse.ArgumentParser(description="Pobieranie assetow Poly Haven (CC0)")
    ap.add_argument("--dst", default=str(ROOT / "data/polyhaven"))
    ap.add_argument("--hdri-res", default="2k", choices=["1k", "2k", "4k"])
    ap.add_argument("--tex-res", default="2k", choices=["1k", "2k", "4k"])
    ap.add_argument("--model-res", default="1k", choices=["1k", "2k"])
    ap.add_argument("--scale", type=float, default=1.0,
                    help="Mnoznik liczby HDRI (np. 0.3 na laptopie)")
    ap.add_argument("--dry-run", action="store_true", help="Tylko wypisz, co zostaloby pobrane")
    args = ap.parse_args()
    dst = Path(args.dst)
    manifest = {"source": "https://polyhaven.com (CC0)", "hdris": {}, "textures": {}, "models": {}}
    total = 0

    print("== HDRI ==")
    for group, ids in pick_hdris(get_json(f"{API}/assets?t=hdris"), args.scale).items():
        manifest["hdris"][group] = []
        for hid in ids:
            f = get_json(f"{API}/files/{hid}")["hdri"][args.hdri_res]["hdr"]
            rel = f"hdris/{group}/{hid}_{args.hdri_res}.hdr"
            total += download(f["url"], dst / rel, f.get("md5"), f.get("size"), args.dry_run)
            manifest["hdris"][group].append(rel)
        print(f"  {group:10s} {len(ids)}")

    print("== Tekstury ==")
    for group, ids in TEXTURE_GROUPS.items():
        manifest["textures"][group] = []
        for tid in ids:
            try:
                files = get_json(f"{API}/files/{tid}")
            except Exception:
                print(f"  (brak {tid} - pomijam)")
                continue
            entry = {"id": tid}
            for key, name in TEXTURE_MAPS.items():
                if name not in files:
                    continue
                f = files[name][args.tex_res]["jpg"]
                rel = f"textures/{group}/{tid}/{key}.jpg"
                total += download(f["url"], dst / rel, f.get("md5"), f.get("size"), args.dry_run)
                entry[key] = rel
            manifest["textures"][group].append(entry)
        print(f"  {group:12s} {len(manifest['textures'][group])}")

    print("== Modele ==")
    for group, ids in MODEL_GROUPS.items():
        manifest["models"][group] = []
        for mid in ids:
            try:
                g = get_json(f"{API}/files/{mid}")["gltf"][args.model_res]["gltf"]
            except Exception:
                print(f"  (brak {mid} - pomijam)")
                continue
            base = f"models/{group}/{mid}"
            total += download(g["url"], dst / base / Path(g["url"]).name, g.get("md5"), g.get("size"), args.dry_run)
            for inc_rel, inc in g.get("include", {}).items():
                total += download(inc["url"], dst / base / inc_rel, inc.get("md5"), inc.get("size"), args.dry_run)
            manifest["models"][group].append(f"{base}/{Path(g['url']).name}")
        print(f"  {group:10s} {len(manifest['models'][group])}")

    if args.dry_run:
        print(f"Do pobrania: {total / 1e9:.2f} GB (bez zapisu)")
        return
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Pobrano {total / 1e9:.2f} GB -> {dst}")


if __name__ == "__main__":
    main()
