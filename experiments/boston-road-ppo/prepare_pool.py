"""Build a reusable Boston road matrix from the existing metro address pools."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path("artifacts/road-networks/boston/ppo")
METRO = Path("results/customer-generation/city-districts")
POINTS_PER_DISTRICT = 72


def select_points(args, root):
    import numpy as np

    sys.path.insert(0, str(METRO.resolve()))
    from build_metro_preview import POOL_RADIUS_KM, read_locations, select_pools

    files = (args.training, args.evaluation)
    station, _, zones, depot = next(record for record in read_locations(files) if record[0] == "DBO3")
    pools, _ = select_pools(zones, depot)
    rng = np.random.default_rng(819571)
    coordinates = [list(depot)]
    districts = [-1]
    splits = [-1]
    labels = []
    scale = 111.2 * np.array([np.cos(np.deg2rad(depot[1])), 1.])
    seen = {tuple(depot)}
    for index, (label, _, points, _) in enumerate(pools):
        eligible = np.round(points / scale + depot, 7)
        eligible = np.unique(eligible, axis=0)
        eligible = [list(point) for point in eligible if tuple(point) not in seen]
        chosen = [eligible[i] for i in rng.choice(len(eligible), POINTS_PER_DISTRICT, replace=False)]
        seen.update(map(tuple, chosen))
        labels.append(label)
        coordinates.extend(chosen)
        districts.extend([index] * POINTS_PER_DISTRICT)
        splits.extend([0] * 40 + [1] * 16 + [2] * 16)
    points = dict(station=station, pool_radius_km=POOL_RADIUS_KM, labels=labels,
                  coordinates=coordinates, districts=districts, splits=splits)
    (root / "points.json").write_text(json.dumps(points, separators=(",", ":")) + "\n")
    print(f"Selected {len(coordinates)-1} stop coordinates from {len(pools)} districts.")


def compute_matrix(args, root):
    import osrm

    coordinates = json.loads((root / "points.json").read_text())["coordinates"]
    engine = osrm.OSRM(storage_config=str(args.network.resolve()), algorithm="MLD",
                       use_shared_memory=False, use_mmap=True,
                       max_locations_distance_table=len(coordinates))
    result = engine.Table(osrm.TableParameters(coordinates=coordinates,
                                              annotations=["duration", "distance"], generate_hints=False))
    if result["code"] != "Ok":
        raise ValueError(f"OSRM table failed ({result['code']})")
    tables = {key: [list(row) for row in result[key]] for key in ("durations", "distances")}
    tables["snap_m"] = [point["distance"] for point in result["sources"]]
    (root / "table.json").write_text(json.dumps(tables, allow_nan=False, separators=(",", ":")) + "\n")
    print(f"Computed directed road tables for {len(coordinates)} locations.")


def package_pool(args, root):
    import numpy as np

    points = json.loads((root / "points.json").read_text())
    tables = json.loads((root / "table.json").read_text())
    coords = np.asarray(points["coordinates"])
    delta = (coords - coords[0]) * 111.2 * np.array([np.cos(np.deg2rad(coords[0, 1])), 1.])
    travel = np.asarray(tables["durations"], dtype=np.float32) / 60
    distance = np.asarray(tables["distances"], dtype=np.float32)
    snap = np.asarray(tables["snap_m"], dtype=np.float32)
    # Use one representative when OSRM reports zero driving time both ways.
    # This keeps more than one copy of a road location out of different splits.
    coincident = np.triu((travel == 0) & (travel.T == 0), k=1)
    keep = ~coincident.any(axis=0)
    travel = travel[np.ix_(keep, keep)]
    distance = distance[np.ix_(keep, keep)]
    coords, delta, snap = coords[keep], delta[keep], snap[keep]
    for matrix in (travel, distance):
        if (matrix.shape != (len(coords), len(coords)) or not np.isfinite(matrix).all()
                or (matrix < 0).any() or np.any(matrix.diagonal())):
            raise ValueError("Expected complete, finite, directed road matrices with zero diagonals")
    if not np.isfinite(snap).all() or snap.max() > 150:
        raise ValueError("Check locations with missing or unusually distant road snaps")
    np.savez_compressed(root / "boston-road-pool.npz", coords=(.5 + delta / 68).astype(np.float32),
                        lon_lat=coords, districts=np.asarray(points["districts"])[keep],
                        splits=np.asarray(points["splits"])[keep], labels=np.asarray(points["labels"]),
                        travel_minutes=travel, road_distance_m=distance, snap_m=snap)
    print(f"Kept {len(coords)} locations. Largest road snapping distance is {snap.max():.1f} metres.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    points = commands.add_parser("points")
    points.add_argument("--training", type=Path, required=True)
    points.add_argument("--evaluation", type=Path, required=True)
    matrix = commands.add_parser("matrix")
    matrix.add_argument("--network", type=Path, default=ROOT.parent / "network/boston.osrm")
    commands.add_parser("package")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    {"points": select_points, "matrix": compute_matrix, "package": package_pool}[args.command](args, args.root)


if __name__ == "__main__":
    main()
