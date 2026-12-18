"""Rebuild archived Boston PDTRP routes and draw them on the offline road graph.

Run `trace` in the training environment and `render` in the OSRM environment.
"""

import argparse
import csv
import hashlib
import json
from math import cos, radians
from pathlib import Path


def trace(args):
    import numpy as np
    import torch

    from experiment import BostonDays, PROFILE_LABELS, TEST_ARMS, TEST_SEED, file_hash, route_metrics
    from evaluate_model_free import nearest_neighbour
    from problems import PDTRP
    from problems.request_events import depot_return_times
    from train import set_decode_type
    from utils import load_model
    from utils.data_utils import dataset_to_input

    with np.load(args.pool) as arrays:
        pool = dict(arrays)
    pool_hash = file_hash(args.pool)
    models, recorded = {}, {}
    for arm in ("profiled", "shuffled"):
        folder = args.archive / f"{arm}-seed0"
        manifest = json.loads((folder / "test.json").read_text())
        checkpoint, = folder.glob("models/*/*/epoch-199.pt")
        if (manifest["pool_sha256"] != pool_hash or manifest["checkpoint_sha256"] != file_hash(checkpoint)
                or manifest["sample_seed"] != TEST_SEED):
            raise ValueError(f"Archive and inputs disagree in {folder}")
        model, config = load_model(str(checkpoint))
        if (config["problem"], config["boston_arm"], config["seed"]) != ("pdtrp", arm, 0):
            raise ValueError(f"Unexpected policy in {checkpoint}")
        set_decode_type(model.eval(), "greedy")
        models[arm] = model
        with (folder / "test.csv").open() as stream:
            for row in csv.DictReader(stream):
                name = arm if row["method"] == "ppo" else row["method"]
                recorded[name, row["test_arm"], int(row["sample"])] = row

    def build_route(name, arm, index, stops, sample, inputs, tour, times, objective, signature):
        scored = route_metrics("pdtrp", pool, stops, sample, tour, times, objective)
        archived = recorded[name, arm, index]
        if (archived["fingerprint"] != signature or any(
                not np.isclose(float(archived[key]), value, atol=.002, rtol=0) for key, value in scored.items())):
            raise ValueError(f"Replay disagrees with archived test score for {name}/{arm}/{index}")
        state = PDTRP.make_state(inputs)
        starts = [0.]
        legs = []
        for target in tour[0, 1:]:
            if state.get_mask()[0, 0, target]:
                raise ValueError(f"Replay chose an unavailable stop in {name}/{arm}/{index}")
            depart = state.cur_times.item()
            state = state.update(target.reshape(1))
            arrive = state.service_start_times[0, -1].item()
            starts.append(arrive)
            legs.append([target.item(), depart, arrive, arrive + 3.])
        returned = depot_return_times(state).item()
        starts.append(returned)
        legs.append([0, state.cur_times.item(), returned, returned])
        if not np.allclose(starts, torch.as_tensor(times).flatten().numpy(), atol=.002, rtol=0):
            raise ValueError(f"Reconstructed event clock disagrees for {name}/{arm}/{index}")
        return dict(legs=legs, drive=scored["driving_minutes"], returned=returned)

    days = []
    points = {0: pool["lon_lat"][0].tolist()}
    with torch.inference_mode():
        for index in args.samples:
            conditions = {}
            for arm in TEST_ARMS:
                data = BostonDays(pool, 2, arm, TEST_SEED, index + 1)
                stops, calls = data.draw(index)
                sample = data.sample(index, stops, calls)
                signature = hashlib.sha256(stops.tobytes() + calls.tobytes()).hexdigest()
                points.update((int(stop), pool["lon_lat"][stop].tolist()) for stop in stops)
                inputs = dataset_to_input(sample, "pdtrp", torch.device("cpu"))
                routes = {}
                for name, model in models.items():
                    cost, _, _, tour, times = model(inputs, mode="recursive", return_pi=True, return_times=True)
                    routes[name] = build_route(name, arm, index, stops, sample, inputs, tour, times, cost.item(), signature)
                tour, times = nearest_neighbour(PDTRP, inputs)
                cost = PDTRP.get_costs(inputs, tour)[0].item()
                name = "nearest_neighbour"
                routes[name] = build_route(name, arm, index, stops, sample, inputs, tour, times, cost, signature)
                conditions[arm] = dict(calls=calls.tolist(), routes=routes)
            days.append(dict(sample=index, stops=stops.tolist(), districts=pool["districts"][stops].tolist(),
                             conditions=conditions))
    districts = [
        dict(label=label, profile=PROFILE_LABELS[i % len(PROFILE_LABELS)],
             locations=pool["lon_lat"][pool["districts"] == i].tolist())
        for i, label in enumerate(pool["labels"])
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = dict(days=days, points=points, labels=pool["labels"].tolist(), districts=districts)
    args.out.write_text(json.dumps(data, separators=(",", ":")))
    print(f"Matched {len(days) * len(TEST_ARMS) * 3} complete routes to the epoch-200 archive.")


def render(args):
    import osrm

    data = json.loads(args.trace.read_text())
    locations = data.pop("points")
    longitude, latitude = locations["0"]
    lon_scale = 111.2 * cos(radians(latitude))

    def project(x, y):
        return [round((x - longitude) * lon_scale, 3), round((y - latitude) * 111.2, 3)]

    def bounds(points, margin):
        xs, ys = zip(*points)
        return [min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin]

    district_points = [[0, 0]]
    for district in data["districts"]:
        district["locations"] = [project(*point) for point in district["locations"]]
        district_points.extend(district["locations"])

    engine = osrm.OSRM(storage_config=str(args.network.resolve()), algorithm="MLD",
                       use_shared_memory=False, use_mmap=True)
    keys = {}
    paths, differences = [], []
    for day in data["days"]:
        stops = [str(stop) for stop in day.pop("stops")]
        day["points"] = [project(*locations[stop]) for stop in stops]
        bounds_points = list(day["points"])
        for condition in day["conditions"].values():
            for route in condition["routes"].values():
                start = 0
                for leg in route["legs"]:
                    target, depart, arrive, _ = leg
                    pair = stops[start], stops[target]
                    if pair not in keys:
                        response = engine.Route(osrm.RouteParameters(
                            coordinates=[locations[stop] for stop in pair],
                            geometries="geojson", overview="simplified", generate_hints=False,
                        ))
                        if response["code"] != "Ok":
                            raise ValueError(f"OSRM could not draw leg {pair}")
                        geometry = response["routes"][0]
                        path = [project(*point) for point in geometry["geometry"]["coordinates"]]
                        if not path:
                            raise ValueError(f"OSRM returned empty geometry for {pair}")
                        keys[pair] = len(paths), geometry["duration"]
                        paths.append(path)
                    path_id, duration = keys[pair]
                    differences.append(abs(duration - (arrive - depart) * 60))
                    bounds_points.extend(paths[path_id])
                    leg.append(path_id)
                    start = target
        day["bounds"] = bounds(bounds_points, 1.)

    if max(differences) > 2:
        raise ValueError(f"Route geometry and benchmark travel time differ by up to {max(differences):.2f} s")
    context, places = [], []
    if args.map_context:
        xmin, ymin, xmax, ymax = bounds([*district_points, *(point for day in data["days"]
                                                            for point in (day["bounds"][:2], day["bounds"][2:]))], 16.)
        with args.map_context.open() as source:
            for line in source:
                feature = json.loads(line)
                geometry = feature["geometry"]
                name = feature["properties"].get("name")
                if geometry["type"] == "Point":
                    if name in {"Boston", "Framingham", "Brockton", "Taunton"}:
                        places.append([name, project(*geometry["coordinates"])])
                    continue
                points = [project(*point) for point in geometry["coordinates"]]
                xs, ys = zip(*points)
                if max(xs) >= xmin and min(xs) <= xmax and max(ys) >= ymin and min(ys) <= ymax:
                    context.append([int("waterway" in feature["properties"]), points])
    district_points.extend(point for _, point in places)
    data.update(paths=paths, context=context, places=places, district_bounds=bounds(district_points, 6.))
    html = Path(__file__).with_name("replay-template.html").read_text()
    embedded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html.replace("__REPLAY_DATA__", embedded))
    print(f"Drew {len(paths)} directed street legs. Maximum route/table difference {max(differences):.3f} s.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    tracer = commands.add_parser("trace")
    tracer.add_argument("--archive", type=Path, required=True, help="The epoch-200 archive directory")
    tracer.add_argument("--pool", type=Path, default=Path("artifacts/road-networks/boston/ppo/boston-road-pool.npz"))
    tracer.add_argument("--samples", nargs="+", type=int, default=[0, 1, 2])
    tracer.add_argument("--out", type=Path, required=True)
    drawer = commands.add_parser("render")
    drawer.add_argument("--trace", type=Path, required=True)
    drawer.add_argument("--network", type=Path, default=Path("artifacts/road-networks/boston/network/boston.osrm"))
    drawer.add_argument("--map-context", type=Path, help="GeoJSON sequence of major OSM roads, rivers and cities")
    drawer.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "trace":
        trace(args)
    else:
        render(args)


if __name__ == "__main__":
    main()
