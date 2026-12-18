# Boston road-network benchmarks

The three arrays evaluate the same 192 held-out days per call-timing condition
used for the 200-epoch PPO comparisons, for PDTRP, PDCTRP, PDTRPTW and PDCTRPTW.
The timing conditions are district profiles, shuffled calls and shifted peaks.
Each output row records its test fingerprint, objective, driving minutes,
lateness, reloads, return time, runtime and route.

| Script | Methods and budgets |
|---|---|
| `hec-boston-road-baselines.sh` | Nearest neighbour, first-come-first-served, online OR-Tools and clairvoyant OR-Tools. Adds earliest deadline and window lookahead for the TW problems. Online uses a 100 ms search cap per replan. The oracle has a 60-second search cap and stops after 10 seconds without improvement. |
| `hec-boston-road-ortools-msa.sh` | OR-Tools MSA under both future priors, with 20 scenarios per decision while unrevealed calls remain, up to 100 ms search per scenario, and four solver workers. |
| `hec-boston-road-ppo-msa.sh` | Greedy PPO and PPO + MSA under both future priors, for all six final checkpoints per problem. Uses 20 scenarios while unrevealed calls remain and up to three PPO-ranked customer candidates, plus a feasible depot action in capacity problems. |

Online OR-Tools replans from the vehicle's current position through the revealed
queue to the physical depot. For the non-time-window oracle, the same day's
online route is a feasible incumbent and the solver uses the simulator's forced
waiting rule. The oracle runs with advance knowledge and a finite search budget.

## What the MSA priors know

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

## Submit from your HEC home directory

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
