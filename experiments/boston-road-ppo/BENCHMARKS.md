# Boston road-network benchmarks

The three arrays evaluate the same 192 held-out days per call-timing condition
used for the 200-epoch PPO comparisons, for PDTRP, PDCTRP, PDTRPTW and PDCTRPTW.
The timing conditions are district profiles, shuffled calls and shifted peaks.
Each output row records its test fingerprint, objective, driving minutes,
lateness, reloads, return time, runtime and route.

| Script | Methods and budgets |
|---|---|
| `hec-boston-road-baselines.sh` | Nearest neighbour, first-come-first-served, online OR-Tools and clairvoyant OR-Tools. Adds earliest deadline and window lookahead for the TW problems. Online uses a 100 ms search cap per replan. The oracle stops after 60 seconds without improvement, with no total cap per solve. |
| `hec-boston-road-ortools-msa.sh` | OR-Tools MSA under both future priors, with 20 scenarios per decision while unrevealed calls remain, up to 100 ms search per scenario, and four solver workers. |
| `hec-boston-road-ppo-msa.sh` | Greedy PPO and PPO + MSA under both future priors, for all six final checkpoints per problem. Uses 20 scenarios while unrevealed calls remain and up to three PPO-ranked customer candidates, plus a feasible depot action in capacity problems. |

Online OR-Tools replans from the vehicle's current position through the revealed
queue to the physical depot. For the non-time-window oracle, the same day's
online route is a feasible incumbent and the solver uses the simulator's forced
waiting rule. Archived Boston array `27046179` used 10 seconds without
improvement and a 60-second per-solve cap for the clairvoyant rows. The
launcher now matches the 60-second patience used in the earlier oracle runs.

## Wave-only benchmark suite

Use these three independent arrays for the district waves from PPO jobs
`27060569` (PDTRP) and `27095670` (the three constrained variants). They
cover all three timing conditions and 192 days per condition. Online OR-Tools
gets **1 s and 5 s per replan** on every day. The array writes separate
`solve-1000ms/` and `solve-5000ms/` shards with method labels
`online_ortools_1s` and `online_ortools_5s`. Pass the parent directory to
the suite summarizer to compare both budgets against PPO and each other.
Only the 5 s pass runs the other classical methods and supplies the online
incumbent for non-window oracles. MSA keeps its 100 ms per-scenario cap.
Each PPO checkpoint is checked against its original
test manifest and each test day against its archived fingerprint.

Sync the experiment directory, including `wave_prior.py`, to the HEC checkout.
Keep the original jobs under `artifacts/road-networks/boston/ppo/hec/` and
the pool at `artifacts/road-networks/boston/ppo/boston-road-pool.npz`.
From HEC home run

```bash
cp "$global_storage/learning-pdtrp/experiments/boston-road-ppo/"hec-boston-wave-{baselines,ortools-msa,ppo-msa}.sh .
sbatch hec-boston-wave-baselines.sh
sbatch hec-boston-wave-ortools-msa.sh
sbatch hec-boston-wave-ppo-msa.sh
```

The arrays contain 144 classical, 144 OR-Tools MSA and 288 GPU PPO tasks.
They set no Slurm time limit or array concurrency cap.
[HEC job arrays](https://lancaster-hec.readthedocs.io/en/latest/jobarrays.html)
· [HEC GPU jobs](https://lancaster-hec.readthedocs.io/en/latest/gpu.html)

`benchmarks.py --arrival-pattern district-waves` selects wave test days and
the pilot's empirical wave prior. The default remains `hourly-profiles`.
Both MSA planners use 8,192 simulated training days (seed 192533) to sample
future citywide call times given the observed clock and call history. They
sample district counts compatible with revealed stops and favour layouts
that fit the sampled waves. At a common query and state the two priors share
future addresses and call times. The profiled prior aligns as many addresses
as possible with their district waves. The shuffled prior assigns times
randomly. Both use training addresses and neither sees future test calls.
The same prior is used on shifted days. If calls remain after minute 291,
the sampler allows a tail up to minute 299. JSON shards record the arrival
pattern and, for wave MSA, the training seed and sample count.

Use the summarizer below with the three new array directories and a distinct
output directory such as `results/customer-generation/boston-wave-benchmarks`.
It pairs greedy PPO and PPO + MSA with every classical and OR-Tools MSA
control per seed. Positive savings favour the first method in each contrast.

## What the hourly MSA priors know

Both priors rebuild the remaining day from the calls observed so far, including
served customers, the known 50-stop total, and the five-district, 4–14 stops per
district design. They use a conditional approximation: the sampler retains
observed districts, samples the remaining active districts, reserves their
minimum counts, and draws the remaining counts with Gamma weights informed by
observed counts. Future addresses come from the training split. Future call
times are drawn uniformly over the remaining call horizon. The profiled prior
uses district profiles truncated to the remaining hours to rank the calls, and
the shuffled prior permutes those times at random. The two priors use paired
random draws at the same observed state. They use a single scenario once all
calls have arrived.

Both planners use the original directed road minutes for every simulated arc,
including legs between observed and sampled addresses. Service takes a known
three minutes. The capacity variants sample remaining demands conditional on
observed load and the daily demand bounds. The TW variants generate future
windows with the Boston opening and closing rules. For the distance-only
problems, OR-Tools scenario completions enforce release-aware dispatch and
automatic waiting when the hypothetical queue is empty.

## Submit the hourly benchmarks from your HEC home directory

Sync the updated checkout to `$global_storage/learning-pdtrp`. The scripts use
the road pool already staged there and the existing epoch-199 checkpoints and
test manifests from arrays `27036870` and `27039488`. They check the pool hash,
and the PPO + MSA driver also checks the checkpoint against the archived
evaluation manifest. [Lancaster HEC job submission](https://lancaster-hec.readthedocs.io/en/latest/submit.html) · [Lancaster HEC GPU jobs](https://lancaster-hec.readthedocs.io/en/latest/gpu.html)

```bash
cp "$global_storage/learning-pdtrp/experiments/boston-road-ppo/"hec-boston-road-{baselines,ortools-msa,ppo-msa}.sh .
sbatch hec-boston-road-baselines.sh
sbatch hec-boston-road-ortools-msa.sh
sbatch hec-boston-road-ppo-msa.sh
```

Each array writes CSV shards and JSON settings under
`$global_storage/learning-pdtrp/artifacts/road-networks/boston/ppo/hec/ARRAY_ID/`.
Copy the three array directories back for analysis. From the local checkout,
pass those directories to the summarizer.

```bash
PYTHONPATH=. .venv/bin/python experiments/boston-road-ppo/summarize_benchmarks.py \
    "$HOME/luna/CLASSICAL_ID" "$HOME/luna/ORTOOLS_MSA_ID" "$HOME/luna/PPO_MSA_ID" \
    --out results/customer-generation/boston-road-benchmarks
```

The summarizer checks completeness and matching fingerprints. It reports means
and 95th percentiles alongside paired objective savings and day-bootstrap
intervals. PPO effects are reported by checkpoint seed.

## Longer online OR-Tools replans on the time-window variants

`hec-boston-road-online-budget.sh` evaluates 1 s and 5 s per-replan search caps
on the first 48 held-out days for each of PDTRPTW and PDCTRPTW under profiled,
shuffled and shifted calls. The 100 ms controls are the matching online
OR-Tools rows from array `27046179`. All three budgets use the same road pool
and online dispatch code. A solve uses the same cap for search and
no-improvement patience, as at 100 ms.

Submit from your HEC home directory after syncing the checkout.

```bash
cp "$global_storage/learning-pdtrp/experiments/boston-road-ppo/hec-boston-road-online-budget.sh" .
sbatch hec-boston-road-online-budget.sh
```

The array writes `solve-1000ms/` and `solve-5000ms/` under its usual
`artifacts/road-networks/boston/ppo/hec/ARRAY_ID/` directory. Copy that array
directory back. The comparison checks matching fingerprints and solver
settings before reporting paired objective and lateness savings, P95 objective
and runtime at all three caps.

```bash
PYTHONPATH=. .venv/bin/python experiments/boston-road-ppo/summarize_ortools_budgets.py \
    "$HOME/luna/hec/ONLINE_SWEEP_ID" \
    --out results/customer-generation/boston-road-ortools-budgets
```

## OR-Tools MSA at the uniform benchmark budgets

These four arrays match the scenario counts, per-scenario hard time caps and
worker allocations from the earlier uniform MSA runs. The clock is the sole
search stopping limit. Each task allocates one core per scenario plus one
parent core. [Uniform benchmark settings](../revealed-ppo/RUNBOOK.md#solver-baselines-on-uniform-test-data)
· [HEC parallel jobs](https://lancaster-hec.readthedocs.io/en/latest/parallel.html)

| Launcher | Scenarios | Search per scenario | CPUs per task |
|---|---:|---:|---:|
| `hec-boston-road-msa-k5-1s.sh` | 5 | 1 s | 6 |
| `hec-boston-road-msa-k10-1s.sh` | 10 | 1 s | 11 |
| `hec-boston-road-msa-k20-1s.sh` | 20 | 1 s | 21 |
| `hec-boston-road-msa-k10-5s.sh` | 10 | 5 s | 11 |

Each evaluates the first 48 held-out Boston days in each problem and call-timing
condition, with both profiled and shuffled future priors and the same scenario
seed as array `27046180`. Once all calls have arrived, the planner solves one
scenario for the fully revealed queue. The archived 20 × 100 ms results
provide a matched Boston reference. At that budget the original array used
four workers.

From your HEC home directory after syncing the checkout, run:

```bash
cp "$global_storage/learning-pdtrp/experiments/boston-road-ppo/"hec-boston-road-msa-k{5-1s,10-1s,20-1s,10-5s}.sh .
sbatch hec-boston-road-msa-k5-1s.sh
sbatch hec-boston-road-msa-k10-1s.sh
sbatch hec-boston-road-msa-k20-1s.sh
sbatch hec-boston-road-msa-k10-5s.sh
```

Copy the four array directories back from
`artifacts/road-networks/boston/ppo/hec/ARRAY_ID/`. The summarizer checks the
solver budgets, worker counts, fingerprints and seeds, then reports mean and
P95 objective, lateness and runtime with paired savings.

```bash
PYTHONPATH=. .venv/bin/python experiments/boston-road-ppo/summarize_msa_budgets.py \
    --k5-1s "$HOME/luna/hec/K5_1S_ID" --k10-1s "$HOME/luna/hec/K10_1S_ID" \
    --k20-1s "$HOME/luna/hec/K20_1S_ID" --k10-5s "$HOME/luna/hec/K10_5S_ID" \
    --out results/customer-generation/boston-road-msa-budgets
```

## Longer OR-Tools MSA searches on district waves

Use the same four budgets and CPU allocations as the hourly sweep above.
Each array has 72 tasks of eight days, covering days 0–47 for each problem
and timing condition under both priors. Each scenario has a hard search cap.
There is no Slurm wall-time directive or concurrency cap. The shared runner
uses the same scenario seed (819575) and district-wave prior as the 192-day
wave reference. The arrays can run independently.

Sync this directory to the HEC checkout and run from home.

```bash
cp "$global_storage/learning-pdtrp/experiments/boston-road-ppo/"hec-boston-wave-msa-k{5-1s,10-1s,20-1s,10-5s}.sh .
sbatch hec-boston-wave-msa-k5-1s.sh
sbatch hec-boston-wave-msa-k10-1s.sh
sbatch hec-boston-wave-msa-k20-1s.sh
sbatch hec-boston-wave-msa-k10-5s.sh
```

Use the completed `hec-boston-wave-ortools-msa.sh` array for `--archived`
and the `hec-boston-wave-ppo-msa.sh` array for the optional `--ppo` comparison.
Copy each array directory from `artifacts/road-networks/boston/ppo/hec/` and
replace the example IDs below with the corresponding local directory names.

```bash
PYTHONPATH=. .venv/bin/python experiments/boston-road-ppo/summarize_msa_budgets.py \
    --arrival-pattern district-waves --archived "$HOME/luna/WAVE_REFERENCE_ID" \
    --k5-1s "$HOME/luna/K5_1S_ID" --k10-1s "$HOME/luna/K10_1S_ID" \
    --k20-1s "$HOME/luna/K20_1S_ID" --k10-5s "$HOME/luna/K10_5S_ID" \
    --ppo "$HOME/luna/WAVE_PPO_MSA_ID" \
    --out results/customer-generation/boston-wave-msa-budgets
```

The standard summary and paired effects use the same 48 days at every budget.
With `--ppo`, `ppo-vs-msa-budgets.csv` reports OR-Tools MSA cost minus PPO
cost by training arm and seed, with paired day-bootstrap intervals. Positive
values favour PPO. The prior column identifies the OR-Tools forecast and the
matching PPO + MSA forecast. Greedy PPO uses no forecast at evaluation.
