# Training PDCTRPTW on revealed customers

## Boston road-network PPO

The [Boston benchmark runbook](../boston-road-ppo/README.md) covers the matched
profiled and shuffled training runs on the directed OSRM matrix. It includes the
held-out address split, shared validation rule, nearest-neighbour comparison
and HEC submission command.

### Continue Boston array 27034232

The continuation resumes all six `epoch-39.pt` training checkpoints and
scores the endpoint at 80 and 120 completed epochs. Both checkpoints use
the original 192 held-out routes per timing condition. The road pool and
original checkpoints are read from their existing locations under
`artifacts/road-networks/boston/ppo/`.

After syncing the updated checkout to the HEC, run these commands from
`$HOME`.

```bash
cp "$global_storage/learning-pdtrp/experiments/boston-road-ppo/hec-boston-road-ppo-continue120.sh" .
sbatch hec-boston-road-ppo-continue120.sh
```

Results are under `artifacts/road-networks/boston/ppo/hec/ARRAY_ID` in the
checkout. Copy both `epoch-80/` and `epoch-120/`, each with six case directories,
to compare the checkpoints with epoch 40.

### Continue Boston array 27035378 to 200 epochs

Resume the six `epoch-119.pt` checkpoints from array 27035378. Each task
trains another 80 epochs and scores its exact endpoints at epochs 160 and
200 on the existing 192 held-out routes per timing condition. The launcher
checks the archived checkpoint and settings hashes in
`experiments/boston-road-ppo/resume-27035378.sha256`. It uses the road pool
and the `epoch-120/` directory already on the HEC.

After syncing the updated checkout to the HEC, submit from `$HOME`.

```bash
cp "$global_storage/learning-pdtrp/experiments/boston-road-ppo/hec-boston-road-ppo-continue200.sh" .
sbatch hec-boston-road-ppo-continue200.sh
```

Copy `epoch-160/` and `epoch-200/` from the new
`artifacts/road-networks/boston/ppo/hec/ARRAY_ID` directory for the paired
comparison with epoch 120.

## Larsen Poisson-arrival pilot

The array runs Chapter 5 A/B/C on PDTRP, then Chapter 7 A/B crossed with
narrow/wide windows on PDTRPTW and on our PDCTRPTW capacity extension. Each task
trains a revealed Transformer with PPO for 10 epochs of 3,200 routes at seed 0.
The current revealed greedy actor supplies the training baseline. Recursive
greedy validation selects the checkpoint on 128 independent Poisson routes
at seed 12345. The task then evaluates that checkpoint on all 21 held-out
dynamism levels from 0% to 100%. Test seed 20 gives 50 routes per level in
Chapter 5 and 100 per level in Chapter 7.

Use the updated checkout on the HEC and submit from `$HOME`.

```bash
cp "$global_storage/learning-pdtrp/experiments/revealed-ppo/revealed-ppo-larsen.sh" .
sbatch revealed-ppo-larsen.sh
```

Logs are in `~/revealed-larsen.ARRAY_ID_TASK.out`. Outputs are under
`artifacts/revealed-ppo/larsen/ARRAY_ID/PROBLEM/SCENARIO/attempt-0/` in the
checkout. The `test/` directory contains the dataset, generation manifest,
nearest-neighbour reference distances and a preview. The `evaluation/`
directory contains per-DoD route scores, summaries and decision timings.
Join a policy sample to `test/samples.csv` on its DoD and the
`group_sample` column. The task also saves the selected checkpoint and
training history under `models/`.

The horizon is eight hours, with a central depot in a normalized 10 km square,
40 km/h travel and log-normal service times with mean 3 minutes and variance
5 minutes squared. Each candidate draws an advance count `a` uniformly from
0 through the nominal mean `mu`, then draws the immediate count from
`Poisson(mu - a)`. Conditional on the count, calls are uniform over the
horizon. Chapter 5 uses nominal means 20, 30 and 40. Chapter 7 uses 40 and
the nine-cell intensity maps in Figure 7.2 for immediate requests, with
uniform advance locations. Chapter 7 reuses the Chapter 5 count convention
and the repository's bounded closing-time sampler because the thesis leaves
parts of those sampling rules unspecified. Dynamic windows open at call time
plus travel from the depot. The sampler uses width bounds of 30–90 or 60–180
minutes and a final closing time of 18:00. The pilot keeps the existing
normalized distance-plus-lateness training objective. At seed 20, realized
window widths average about 59 minutes in the narrow cases and 116 minutes
in the wide cases. Table 7.1 reports 89.1 and 143.7 minutes, respectively.

Training samples the candidate process without exact DoD quotas. Every
training batch shares one realized customer count, with advance counts drawn
independently conditional on that total. The realized size varies between
batches and has no imposed upper bound. This keeps the candidate distribution
for each route while permitting the existing dense collation. Validation
uses batch size 1. Test quotas condition on exact realized DoD. For example,
a 5% group can only contain totals divisible by 20. The fixed-count MSA
prior is unsuitable for this benchmark.

Use `--larsen-scenario 5-A` through `5-C` or `7-A-narrow`,
`7-A-wide`, `7-B-narrow` and `7-B-wide` in `run.py`. Optional
`--min_dod` and `--max_dod` bounds apply to the nominal rate,
`(mu - a) / mu`, rather than the realized ratio. To export a standalone
benchmark for an existing checkpoint, run the generator and pass the
`dod-*.txt` files to `evaluate_trained_policy.py` with matching problem and
physical-time settings.

```bash
python generate_larsen_data.py --chapter 7 --scenario B-narrow --problem pdctrptw \
    --seed 20 --output-dir artifacts/benchmarks/larsen/chapter7-b-narrow-pdctrptw
```

[Larsen's thesis, Chapters 5 and 7](https://orbit.dtu.dk/files/5261816/imm143.pdf)

### Longer Larsen runs and solver baselines

The follow-up keeps all 231 frozen DoD files from HEC job `26592592` and
verifies their hashes. The GPU array crosses the 11 pilot scenarios with
seeds 0–2 and two training arms. Both arms train from scratch for 200 epochs
of 3,200 routes with the pilot's revealed Transformer, actor baseline and
PPO settings. The Poisson arm retains random daily totals. The fixed-count
arm draws the same advance-count prior and fixes the immediate count to
`mu - a`. Both use the same Poisson validation set within each scenario and
save the validation winner through 10, 50, 100 and 200 completed epochs.
Each saved winner is evaluated greedily on the full test set.

From `$HOME` on HEC, with the updated checkout, submit the four arrays.
They can run concurrently.

```bash
cp "$global_storage/learning-pdtrp"/experiments/revealed-ppo/revealed-ppo-larsen-{long,online,oracle,msa}.sh .
sbatch revealed-ppo-larsen-long.sh
sbatch revealed-ppo-larsen-online.sh
sbatch revealed-ppo-larsen-oracle.sh
sbatch revealed-ppo-larsen-msa.sh
```

| Method | Test cohort | Search budget |
| --- | --- | --- |
| Nearest neighbour, FCFS and earliest deadline for time windows | Full | Greedy dispatch |
| Online OR-Tools | First 25 routes per DoD file | 30 ms, 100 ms, 1 s and 5 s per replan |
| Clairvoyant OR-Tools | Same first 25 | 60 s without improvement, capped at 180 s per route |
| Poisson MSA with OR-Tools | Same first 25 | 10 parallel scenarios at 1 s per scenario |

Earliest deadline can reload before serving the most urgent revealed
customer. Online OR-Tools uses mean service times during planning. Poisson
MSA draws future requests using the nominal count, the observed advance
count and the time left in the eight-hour calling period. It samples service
times for all unserved requests and uses the scenario's spatial and
time-window priors. Its simulated future demands use the simulated day size
and the pilot's demand generator. Already revealed demands stay fixed.
The clairvoyant solver sees the complete instance and provides a
budget-limited reference score.

Outputs are under `artifacts/revealed-ppo/larsen-followup-26592592/`.
After all arrays complete, join the results by scenario, DoD and sample ID.
The summary reports separate full-cohort and first-25 comparisons and
pairs the two training arms within seed at each budget. Use the array job
IDs printed by `sbatch`.

```bash
python experiments/revealed-ppo/summarize_larsen_followup.py \
    artifacts/revealed-ppo/larsen-followup-26592592 \
    --training TRAIN_JOB --online ONLINE_JOB --oracle ORACLE_JOB --msa MSA_JOB
```

## Revealed versus full-graph encoding

The primary comparison is the difference in online greedy route cost between two policies trained from scratch. Each of three seeds initializes a pair of identical capacity-aware Transformers and generates identical instances for the two arms each epoch. The full arm encodes all customers during PPO. The revealed arm masks unannounced tokens in encoder attention and graph pooling, caches embeddings between calls, and records the revealed set independently of action feasibility for PPO replay.

Both arms use 50 customers, uniform training locations, DoD 0.2–0.8, a 10-hour call horizon, wide windows, 200 epochs of 12,800 instances, batch size 256, Adam at 0.0001, and four PPO passes. The objective is distance plus total service-start lateness. Both use the existing batched full-graph greedy **training baseline** for their advantage estimates. This holds the baseline procedure fixed while changing the information available to the actor. Recursive greedy validation selects the lowest equally weighted mean on fixed validation sets at DoD 0.2, 0.5 and 0.8, every two epochs and at the final epoch.

## Uniform versus skewed training at 50 customers

The 24 tasks train PDTRP, PDCTRP, PDTRPTW and PDCTRPTW from scratch, with three paired seeds per problem and training distribution. One arm trains on uniform locations and call times. The other uses `--skew-spatio-temporal-v2`, with unequal quadrant densities, early and late call patterns, and randomized customer IDs.

Both arms train for 200 epochs with raw decoder scores, revealed PPO, the current revealed greedy baseline, 12,800 instances per epoch and four PPO passes. All actors receive time and arrival features. The time-window variants use wide windows, distance plus lateness, deadline slack, and their supported action lookahead.

Each pair uses the same six validation files, with 64 routes per combination of uniform or skewed training distribution and DoD 0.2, 0.5 or 0.8. Those files use seed `26415`. The launcher preserves the best checkpoint through each of 100, 140 and 200 completed epochs, selected by mean validation cost.

The test set uses seed `26414` and contains 100 routes per problem, location family and DoD. Each checkpoint runs once on a single CPU thread with greedy dispatch. The test families are uniform, skewed, skewed with dynamic calls shuffled within each instance, and ORTEC-derived locations. The shuffled test keeps customer positions and the set of call times and breaks their association. The log and `cpu.txt` identify the machine used for timing.

Sync the updated checkout and upload the prepared data from the local repository. [HEC login details](https://lancaster-hec.readthedocs.io/en/latest/login.html)

```bash
scp -r artifacts/revealed-ppo/data/main-table-26414 trainer1@wayland-2022.hec.lancaster.ac.uk:
```

From your HEC home directory, stage the data and submit one array. Each task requests one GPU by count on `astro`. [HEC GPU guide](https://lancaster-hec.readthedocs.io/en/latest/gpu.html)

```bash
cp -R main-table-26414 "$global_storage/learning-pdtrp/artifacts/revealed-ppo/data/"
cp "$global_storage/learning-pdtrp/experiments/revealed-ppo/revealed-ppo-main-table.sh" .
sbatch revealed-ppo-main-table.sh
```

Logs appear in `~/revealed-main.ARRAY_ID_TASK.out`. Results are under `artifacts/revealed-ppo/main-table/ARRAY_ID/PROBLEM/TRAINING_FAMILY/seed-SEED/` in the HEC checkout. After the array completes, replace `ARRAY_ID` with the job number to write `metrics.csv` and `paired.csv` in the array results directory.

```bash
module add miniforge
cd "$global_storage/learning-pdtrp"
.venv/bin/python experiments/revealed-ppo/summarize_main_table.py artifacts/revealed-ppo/main-table/ARRAY_ID
```

`paired.csv` gives skew-trained minus uniform-trained cost on identical instances at each budget. Look at the skewed and shuffled-call tests together. A smaller gain after shuffling is evidence that the intact call pattern contributed to the advantage. Uniform and ORTEC test results measure transfer. `metrics.csv` also reports distance, lateness, p99 cost and p95 CPU decision latency.

### Add the ORTEC-trained arm

The separate 12-task array trains one policy from scratch for each problem and seed in the 50-customer study. It uses the same 200 epochs, common validation files, checkpoint budgets and test routes. Each training instance samples a source uniformly from ten public ORTEC maps, then samples 50 distinct customer locations on that map and retains its depot. Training uses Euclidean distances and synthetic calls, service durations and demands, as in the uniform arm. Window openings and closings follow the same synthetic rules at the new locations.

The ORTEC test source is `00c5356f`. All ten training files have distinct source identities and zero exact coordinate overlap with that file. The training bundle records the file hashes, original source links, and CC BY-NC 4.0 attribution. [ORTEC competition sources and license](https://github.com/ortec/euro-neurips-vrp-2022-quickstart/tree/main/instances)

Sync the updated checkout. Upload the prepared source bundle from the local repository. [HEC login details](https://lancaster-hec.readthedocs.io/en/latest/login.html)

```bash
scp -r artifacts/revealed-ppo/data/ortec-training-sources trainer1@wayland-2022.hec.lancaster.ac.uk:
```

From your HEC home directory, stage the sources next to the existing `main-table-26414` bundle and submit the ORTEC array. [HEC GPU guide](https://lancaster-hec.readthedocs.io/en/latest/gpu.html)

```bash
cp -R ortec-training-sources "$global_storage/learning-pdtrp/artifacts/revealed-ppo/data/"
cp "$global_storage/learning-pdtrp/experiments/revealed-ppo/revealed-ppo-main-table-ortec.sh" .
sbatch revealed-ppo-main-table-ortec.sh
```

Logs appear in `~/revealed-ortec.ARRAY_ID_TASK.out`. The new array writes under `artifacts/revealed-ppo/main-table/ORTEC_ARRAY_ID/PROBLEM/ortec-locations/seed-SEED/`. After both arrays finish, replace the two array IDs in the report command. The report checks that all arms used the same validation and test inputs, then writes three-arm `metrics.csv` and `paired.csv` in the ORTEC array directory.

```bash
module add miniforge
cd "$global_storage/learning-pdtrp"
.venv/bin/python experiments/revealed-ppo/summarize_main_table.py \
    artifacts/revealed-ppo/main-table/MAIN_ARRAY_ID \
    --ortec-array artifacts/revealed-ppo/main-table/ORTEC_ARRAY_ID
```

### Solver baselines on skewed test data

The six CPU arrays use the existing `main-table-26414` bundle. Each array has 24 tasks for four problems, three DoDs and two call patterns, with all 100 instances per cell. Task 0 starts with PDTRP, intact calls and DoD 0.2. DoD varies fastest, then call pattern, then problem. All jobs verify the staged input checksums.

| Array | Settings |
|---|---|
| `skew-online` | Online OR-Tools at 30 ms, 100 ms, 1 s and 5 s per replan |
| `skew-oracle` | Clairvoyant OR-Tools with 60 s without a strict best improvement per solve |
| `skew-msa-k5-1s` | Five scenarios, 1 s per scenario |
| `skew-msa-k10-1s` | Ten scenarios, 1 s per scenario |
| `skew-msa-k20-1s` | Twenty scenarios, 1 s per scenario |
| `skew-msa-k10-5s` | Ten scenarios, 5 s per scenario |

Online OR-Tools replans from revealed requests, using the three-minute service prior mean. MSA uses seed 0 and samples service durations and future requests. Its intact scenarios use the skew-v2 prior. Its shuffled-call scenarios use the same spatial prior and shuffle simulated dynamic call times before determining which requests are still in the future. The clairvoyant oracle sees all requests and their realized service durations.

For PDTRP and PDCTRP, the clairvoyant oracle minimizes distance and obeys the simulator's dispatch rule throughout the route. It waits for the next call only when no revealed requests remain unserved. PDCTRP can also choose a legal depot return. New results identify this rule as `static_wait_policy: forced_wait_only` in `summary.json`. The evaluator checks the solved route in the simulator. A row with `simulator_seed_fallback` reports the simulator-feasible initial route when the integer model and simulator disagree.

After syncing, submit from your HEC home directory. The online and oracle jobs each use one core on `serial`. MSA uses one worker per scenario, plus one parent core, on `parallel`. The four MSA arrays together use at most 308 cores with the supplied throttles. [HEC serial jobs](https://lancaster-hec.readthedocs.io/en/latest/submit.html) · [HEC parallel jobs](https://lancaster-hec.readthedocs.io/en/latest/parallel.html)

```bash
cp "$global_storage/learning-pdtrp"/experiments/revealed-ppo/revealed-ppo-skew-*.sh .
sbatch revealed-ppo-skew-online.sh
sbatch revealed-ppo-skew-oracle.sh
sbatch revealed-ppo-skew-msa-k5-1s.sh
sbatch revealed-ppo-skew-msa-k10-1s.sh
sbatch revealed-ppo-skew-msa-k20-1s.sh
sbatch revealed-ppo-skew-msa-k10-5s.sh
```

Logs are in `~/skew-METHOD.ARRAY_ID_TASK.out`. Results go to `artifacts/revealed-ppo/skew-baselines/ARRAY_ID/METHOD/PROBLEM/CALL_PATTERN/dod-DOD/`. Online budgets write `samples.csv` and `summary.json` under `solve-SECONDSs/`. The oracle writes the same two files directly in the cell directory. MSA writes `results.solve-SECONDSs.json` with per-instance scores. Pair with the policy results by problem, call pattern, DoD and zero-based sample ID. The online timer measures solver time, and the MSA and policy route timers include their execution loops.

#### Rerun the distance-only oracle using online routes

Rerun the PDTRP and PDCTRP oracle cells. Reuse the online OR-Tools, MSA and time-window oracle results. Each new solve starts from the better OR-Tools assignment among the shortest saved online route and the nearest-feasible route. The evaluator keeps the shortest route that passes simulator replay, including the saved online route if needed. Each solve uses 60 seconds of search without a strict improvement.

After syncing the Python changes and launchers, run these commands from the HEC home directory. [HEC job array guide](https://lancaster-hec.readthedocs.io/en/latest/jobarrays.html)

```bash
cp "$global_storage/learning-pdtrp/experiments/revealed-ppo/revealed-ppo-skew-oracle-online-seeded.sh" .
sbatch revealed-ppo-skew-oracle-online-seeded.sh

cp "$global_storage/learning-pdtrp/experiments/revealed-ppo/hec-seed20-oracle-online-seeded.sh" .
sbatch hec-seed20-oracle-online-seeded.sh
```

The first array covers the 12 skewed and shuffled-call cells. Each task uses the newest completed online result for its cell with all four budgets present. If those results are still running, submit the rerun after they finish. The second array covers the original seed-20 uniform and ORTEC-location benchmarks at 50 and 100 customers. It uses the saved 1 s and 5 s online routes from PDTRP array `25958837` and PDCTRP array `25989872`. All three DoDs now need a solve because the dispatch rule depends on when requests arrive.

The skewed results go under `artifacts/revealed-ppo/skew-baselines/ARRAY_ID/oracle-online-seeded/`. The seed-20 results go under `results/oracle-online-seeded/ARRAY_ID/`. The new columns in `samples.csv` give the online seed source, its distance, distance saved and the source of the final route. A zero saving means the oracle matched the best online result supplied for that instance.

### Solver baselines on uniform test data

These arrays use the 12 uniform 50-customer files already staged in
`artifacts/revealed-ppo/data/main-table-26414/test/`. Each array evaluates
all 100 instances for each problem and DoD (0.2, 0.5 and 0.8). Each task
verifies the input against `uniform-26414-test50.sha256`, which records the
same file hashes as the PPO-MSA benchmark.

Use the same solve budgets as the skewed comparison. Online OR-Tools gets
30 ms, 100 ms, 1 s and 5 s per replan. The four MSA arrays use 5, 10 or 20
scenarios at 1 s per scenario and 10 scenarios at 5 s per scenario. MSA
samples uniform locations, uniform dynamic call times and service durations
at scenario seed 0. The single-core online and oracle jobs use `serial`.
Each MSA task uses `parallel` with one worker per scenario plus one parent
core. [Lancaster HEC job arrays](https://lancaster-hec.readthedocs.io/en/latest/jobarrays.html)
· [Lancaster HEC parallel jobs](https://lancaster-hec.readthedocs.io/en/latest/parallel.html)

After syncing the checkout, submit from your HEC home directory.

```bash
cp "$global_storage/learning-pdtrp/experiments/revealed-ppo"/revealed-ppo-uniform-*.sh .
sbatch revealed-ppo-uniform-online.sh
sbatch revealed-ppo-uniform-msa-k5-1s.sh
sbatch revealed-ppo-uniform-msa-k10-1s.sh
sbatch revealed-ppo-uniform-msa-k20-1s.sh
sbatch revealed-ppo-uniform-msa-k10-5s.sh
```

Once the online array finishes, submit the oracle. Each solve uses 60 s
without strict improvement. For PDTRP and PDCTRP, the oracle obeys forced
waiting and uses the shortest validated route from the saved online budgets
as a starting candidate. Each of those cells finds its newest completed
online result automatically.

```bash
sbatch revealed-ppo-uniform-oracle.sh
```

Results go to
`artifacts/revealed-ppo/uniform-baselines/ARRAY_ID/METHOD/PROBLEM/dod-DOD/`.
Online scores are under `solve-SECONDSs/`, oracle scores are in
`samples.csv`, and MSA scores are in `results.solve-SECONDSs.json`.
Use the recorded file digest and zero-based sample ID to join to the uniform
PPO results.

## PDTRPTW credit assignment

The array trains three PPO arms from scratch with the same actor, training
seeds 0–2, and epoch data. It crosses both uniform and skew-v2 training
families for 18 jobs. Each task uses 12,800 instances per epoch and four PPO
passes. The pilot trains for 40 epochs and the follow-up trains for 200.

| Arm | Advantage and auxiliary target |
|---|---|
| `route` | The existing sampled route advantage against the current greedy actor |
| `decision` | An undiscounted cost-to-go advantage at each decision, using a learned remaining-cost baseline |
| `rollout` | The same per-decision advantage plus an auxiliary preference between two actions at the same state |

The per-decision arms charge distance on executed travel, positive lateness
at service start, and the return to the depot at the final visit. These
costs sum to the existing route objective. Interrupted choices remain in
the trace and carry subsequent costs. Padding after a route finishes is
excluded from the PPO and value losses.

The rollout arm labels at most two decisions per collection batch, one on
each of the first two routes, using the decision with a feasible candidate
closest to zero slack among states with at least two legal actions. It
compares the sampled action and the actor's highest-ranked legal
alternative on the same five sampled futures, with shared sampled service
times and the same greedy continuation policy. The mean difference in
remaining distance plus lateness gives a soft preference target
(sigmoid at one objective unit). The preference loss has weight 1. The
teacher uses the fixed customer count and observed advance calls to
configure the scenario prior. The actual unrevealed calls and realized
service times are hidden.

Use the staged `main-table-26414` bundle. All arms use the same six
seed-26415 validation files and select the checkpoint with the lowest
equally weighted validation mean observed by the end of the training budget.
Evaluation is greedy on one CPU thread, on all 100 instances per seed-26414
test file across uniform, intact skew, shuffled skew and ORTEC locations at
DoD 0.2, 0.5 and 0.8.

### Submit the 200-epoch comparison

After syncing the checkout, submit from your HEC home directory. The 200-epoch
array requests one GPU per task by count on `astro` with a 20-hour wall limit.
Each run sees 2,560,000 training instances and takes 40,000 optimizer steps.
[Lancaster HEC GPU jobs](https://lancaster-hec.readthedocs.io/en/latest/gpu.html)

```bash
cp "$global_storage/learning-pdtrp/experiments/revealed-ppo/hec-pdtrptw-credit-200.sh" .
sbatch hec-pdtrptw-credit-200.sh
```

Use the pilot launcher for a new 40-epoch comparison.

```bash
cp "$global_storage/learning-pdtrp/experiments/revealed-ppo/hec-pdtrptw-credit.sh" .
sbatch hec-pdtrptw-credit.sh
```

The array writes `artifacts/revealed-ppo/pdtrptw-credit/ARRAY_ID/`. From the
checkout, summarize the completed array with its actual ID.

```bash
.venv/bin/python experiments/revealed-ppo/summarize_pdtrptw_credit.py \
    artifacts/revealed-ppo/pdtrptw-credit/ARRAY_ID
```

The summary reads the epoch budget from the array and checks that all arms
completed it with matched epoch data seeds. It validates the shared input
manifests and pairs greedy test routes by checkpoint seed and sample ID.
`credit-comparison.csv` reports the mean objective and its distance and
lateness components, the late-route rate, P95, P99, mean of the worst 5%,
and greedy route time. `credit-runs.csv` records training time, GPU, label
count and the selected checkpoint epoch. Use the per-seed rows to check how
consistently the gains replicate.

## PPO-MSA on CPU and GPU

Each array has 288 tasks covering all 24 uniform-trained and skew-trained
checkpoints from job `26538350`. Each checkpoint uses the validation winner
through 200 epochs and runs on its problem's 12 seed-`26414` test files.
These cover uniform, intact skewed, shuffled skewed and ORTEC locations
at DoDs 0.2, 0.5 and 0.8. Each task evaluates all 100 instances at five and ten
scenarios, with scenario seed 0. CPU and GPU use the same inputs and one CPU
thread for scenario sampling. The GPU task uses one L40 or L40S for batched
policy inference and simulation.

The checkpoint supplies up to two ranked feasible customers plus a depot
return when legal. Each scenario votes for the first action with the lowest
cost under its greedy PPO completion. The simulator starts each branch at
the observed time, position and load. It reveals sampled requests as their
calls occur and uses sampled service durations in planning. Scenario priors
follow each test family. Both jobs verify the checkpoint, dataset and ORTEC
source hashes.

After syncing the checkout to HEC, run from your HEC home directory.
[Lancaster job arrays](https://lancaster-hec.readthedocs.io/en/latest/jobarrays.html)
· [Lancaster GPU jobs](https://lancaster-hec.readthedocs.io/en/latest/gpu.html)

```bash
cp "$global_storage/learning-pdtrp/experiments/revealed-ppo"/hec-ppo-msa-{cpu,gpu}.sh .
sbatch hec-ppo-msa-cpu.sh
sbatch hec-ppo-msa-gpu.sh
```

Results are under `artifacts/revealed-ppo/ppo-msa/ARRAY_ID/DEVICE/` in the HEC
checkout, where `DEVICE` is `cpu` or `cuda`. Each scenario-count directory
contains per-route results in `samples.csv` and a `summary.json` written
after all 100 routes finish. Route times include scenario sampling, tensor
transfers, inference and simulator execution, with CUDA synchronized at the
route boundaries. Checkpoint loading and the initial dataset file read are
outside the timer.

After both arrays complete, substitute their Slurm job IDs in this command
from the HEC checkout. It writes `cpu-gpu-timing.csv` beside the GPU array's
`cuda` directory and prints pooled speedups by scenario count and GPU model.
The CSV includes objectives and branch counts to expose CPU/GPU differences
in the routes actually taken.

```bash
.venv/bin/python experiments/revealed-ppo/summarize_ppo_msa_timing.py \
    artifacts/revealed-ppo/ppo-msa/CPU_ARRAY_ID/cpu \
    artifacts/revealed-ppo/ppo-msa/GPU_ARRAY_ID/cuda
```

## PPO-MSA with 20 scenarios

The GPU array pairs 10 and 20 scenarios on the same allocation for each
checkpoint, test file and scenario seed. It reuses all 24 200-epoch-budget
checkpoints and all 48 seed-26414 test files from the 50-customer benchmark.
The first 288 tasks use scenario seed 0. The remaining 144 tasks repeat
all PDCTRPTW cells with scenario seeds 1 and 2. Each task runs both counts
on all 100 instances in its file, for 43,200 paired route evaluations.
Both counts use the original candidate rule and one greedy PPO completion
per candidate and sampled future.

After syncing the checkout, submit from your HEC home directory.

```bash
cp "$global_storage/learning-pdtrp/experiments/revealed-ppo/hec-ppo-msa-k20.sh" .
sbatch hec-ppo-msa-k20.sh
```

Results are under `artifacts/revealed-ppo/ppo-msa-k20/ARRAY_ID/cuda/`.
After the array completes, run the comparison from the HEC checkout.

```bash
.venv/bin/python experiments/revealed-ppo/summarize_ppo_msa_scenarios.py \
    artifacts/revealed-ppo/ppo-msa-k20/ARRAY_ID/cuda
```

The report checks all 432 pairs and writes `k10-vs-k20.csv` beside the
`cuda` directory. It reports means, P95 and P99 objectives, the mean of the
worst 5% of objectives, mean lateness and late-route rate, paired wins and
losses, and route time. Use the seed-0 rows for coverage across all four
problems. PDCTRPTW also has separate rows for each scenario seed and rows
pooled across all three. The number of distinct test instances is recorded
alongside the number of paired route evaluations.

## Transfer to 100 customers

These jobs run the same 24 validation-selected, 50-customer checkpoints from
array `26538350` on the existing seed-20 datasets under
`datasets/{uniform-uniform,ortec-locations}/`. There are 24 files across the
four problems, the two test families and DoDs 0.2, 0.5 and 0.8. The call
horizon is 20 hours, preserving the 0.2 hours per customer used at 50.
The dataset hashes match the archived OR-Tools MSA evaluations. The
capacity, service and time-window settings come from the established
100-customer benchmark.

Each device array tests all 100 instances per file with greedy PPO and
five-scenario PPO-MSA. Each task runs 25 instances so the long evaluations
are independently schedulable. Uniform and ORTEC scenarios use their
corresponding geographic priors. Checkpoint, sample offset, device and
scenario settings are recorded with each result.

After syncing the checkout to HEC, run from your HEC home directory.
[Lancaster job arrays](https://lancaster-hec.readthedocs.io/en/latest/jobarrays.html)
· [Lancaster GPU jobs](https://lancaster-hec.readthedocs.io/en/latest/gpu.html)

```bash
cp "$global_storage/learning-pdtrp/experiments/revealed-ppo"/hec-ppo-transfer100-{cpu,gpu}.sh .
sbatch hec-ppo-transfer100-cpu.sh
sbatch hec-ppo-transfer100-gpu.sh
```

Results are under `artifacts/revealed-ppo/ppo-transfer100/ARRAY_ID/DEVICE/`.
From the HEC checkout, replace the two job IDs after the arrays finish.
The report writes paired objectives, greedy and PPO-MSA timings, and
CPU/GPU speedups per 25-instance chunk to `cpu-gpu-timing.csv` beside the
GPU array's `cuda` directory. Greedy timing covers model inference and
simulation. PPO-MSA timing also includes instance preparation and scenario
sampling.

```bash
.venv/bin/python experiments/revealed-ppo/summarize_ppo_msa_timing.py --transfer100 \
    artifacts/revealed-ppo/ppo-transfer100/CPU_ARRAY_ID/cpu \
    artifacts/revealed-ppo/ppo-transfer100/GPU_ARRAY_ID/cuda
```

## Direct training at 100 and 200 customers

The 100-customer array trains PDTRP, PDCTRP, PDTRPTW and PDCTRPTW from
scratch with seeds 0–2. The optional 200-customer pilot runs PDTRP and
PDCTRPTW with seed 0 to measure the cost of training at that size. Customer
counts exclude the depot and are fixed throughout training. Both arrays
use uniform locations and call times, DoD 0.2–0.8, and the main-table
revealed-PPO configuration with raw decoder scores, the current revealed
greedy baseline, four PPO passes and Adam at 0.0001. The time-window models
use wide windows, deadline slack, action lookahead and distance plus
service-start lateness. PDCTRPTW uses the capacity-aware lookahead.

| Customers | Call horizon | Epochs | Instances per epoch | Batch size | Best-validation milestones | HEC limit |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | 20 h | 100 | 6,400 | 128 | 20, 50, 100 | 24 h |
| 200 | 40 h | 20 | 3,200 | 64 | 5, 10, 20 | 12 h |

The smaller batches keep 50 batches per epoch and roughly the same number
of customer visits per epoch as the 50-customer main-table runs. Attention
and PPO replay still cost more at larger sizes. The launcher uses the
established 0.2 hours per customer and the existing service-time, speed,
capacity and time-window settings. Validation uses a separate fixed seed
and 64 uniform instances at each of DoDs 0.2, 0.5 and 0.8. It runs every
five epochs and selects on equally weighted mean greedy cost.

The 100-customer array checks and reuses the six archived seed-20 test
files per problem across uniform and ORTEC locations. The 200-customer
pilot generates three uniform test files per problem using seed `26416`.
Each test file has 100 routes. Each task evaluates its validation-selected
model and the corresponding uniform-trained 50-customer checkpoint
from array `26538350` on the same routes, using single-threaded CPU greedy
dispatch. The transfer checkpoint was selected through 200 training
epochs. This comparison measures the practical gain over deploying the
archived model directly, with different training route budgets.

After syncing the checkout, run from HEC home. Each task requests one
GPU by count on `astro`. [Lancaster GPU jobs](https://lancaster-hec.readthedocs.io/en/latest/gpu.html)

```bash
cp "$global_storage/learning-pdtrp/experiments/revealed-ppo/hec-ppo-train100.sh" .
sbatch hec-ppo-train100.sh
```

The optional 200-customer pilot has its own submission command. Run it
from HEC home when ready.

```bash
cp "$global_storage/learning-pdtrp/experiments/revealed-ppo/hec-ppo-train200-pilot.sh" .
sbatch hec-ppo-train200-pilot.sh
```

Outputs are in `artifacts/revealed-ppo/train-N/ARRAY_ID/PROBLEM/seed-SEED/`.
`paired.csv` reports the route-paired cost change, distance, lateness,
tail cost and latency by test file. Negative objective change favours
the model trained at the test size. `models/` contains milestone models
and periodic training checkpoints. Its `history.csv` records epoch time,
validation cost and peak GPU allocation as training progresses. On
completion the task copies the history and selection metadata to the case
directory and writes the paired test results.

## Five-hour PDCTRPTW horizon

The six tasks train uniform and skew-v2 policies at a 5-hour call horizon
with three matched training seeds. They reuse the main-table architecture,
the 200-epoch budget, the DoD range 0.2–0.8, and the distance-plus-lateness
objective. The wide 60–180 minute window preset and two-hour closing
allowance stay fixed. Realized windows are regenerated for the shorter
horizon with the same customer-specific random draws.

Each task generates its paired 5-hour files from the existing validation seed
`26415` and test seed `26414`. It verifies the 10-hour file checksums and the
matched locations, advance requests, service durations, demands and
relative dynamic call times. Validation uses 64 routes per combination of
uniform or intact skewed data and DoD. Evaluation uses all 100 routes per
file at DoDs 0.2, 0.5 and 0.8 for uniform, intact skewed and shuffled skewed
calls. Each task tests its new checkpoint and the corresponding archived
checkpoint from job `26538350` on both horizons with greedy dispatch.

After syncing the checkout, run from your HEC home directory. Each task
requests one GPU by count on `astro`. The archived inputs and checkpoints
are read from their main-table locations. [Lancaster GPU jobs](https://lancaster-hec.readthedocs.io/en/latest/gpu.html)

```bash
cp "$global_storage/learning-pdtrp/experiments/revealed-ppo/hec-pdctrptw-5h.sh" .
sbatch hec-pdctrptw-5h.sh
```

Results are under `artifacts/revealed-ppo/pdctrptw-5h/ARRAY_ID/`. From the
checkout, replace `ARRAY_ID` after the array finishes.

```bash
.venv/bin/python experiments/revealed-ppo/pdctrptw_horizon_study.py summarize \
    artifacts/revealed-ppo/pdctrptw-5h/ARRAY_ID
```

`metrics.csv` reports objective, distance, lateness and mean opportunity
counts per route. With future calls pending, it counts how many decisions
offer at least two feasible customers or a choice spanning southwest and
northeast. It also counts those choices when the vehicle can depart
immediately for the candidate customers. Depot returns are outside the
customer counts. `paired.csv` compares training horizons and training
distributions on the same test files. The positive
`additional_intact_advantage` in `forecast-effect.csv` means skew training
reduced cost more on intact calls than on shuffled calls.

## Fine-tune with more weight on lateness

Array tasks 0–2 train with `distance + lateness`. Tasks 3–5 train with `distance + 2 × lateness`. Each pair restores the same seed's actor, Adam state and saved RNG state from `continuation/26517908/seed-SEED/models/*/*/epoch-99.pt`. Both arms run epochs 100–139 with raw decoder scores and the current revealed greedy baseline. The same training weight applies to the sampled and baseline routes in each arm.

Both arms select their best fine-tuning checkpoint using `distance + lateness` on the existing validation sets. They evaluate the selected checkpoints with greedy dispatch on the already uploaded test set `data/26413` using that same objective. That test set was used to identify the lateness gap, so the comparison measures the trade-off on a known benchmark.

Sync the updated checkout and run from your HEC home directory. Each task requests one GPU by count on `astro`. [HEC GPU guide](https://lancaster-hec.readthedocs.io/en/latest/gpu.html)

```bash
cp "$global_storage/learning-pdtrp/experiments/revealed-ppo/revealed-ppo-lateness.sh" .
sbatch revealed-ppo-lateness.sh
```

Logs go to `~/revealed-lateness.ARRAY_ID_TASK.out`. Checkpoints, histories, and greedy evaluations go to `artifacts/revealed-ppo/lateness/ARRAY_ID/seed-SEED/gamma-WEIGHT/` in the HEC checkout.

Once all six tasks finish, replace `ARRAY_ID` with the array job number to write `metrics.csv` and `paired.csv` in the array's results directory. The report includes the archived raw-100 and capacity-aware reference evaluations from the same test set.

```bash
module add miniforge
cd "$global_storage/learning-pdtrp"
.venv/bin/python experiments/revealed-ppo/summarize_lateness.py artifacts/revealed-ppo/lateness/ARRAY_ID
```

Compare the `gamma-2` and `gamma-1` results per seed. Use mean objective and distance to measure the cost of any reliability gain. Use the p99 objective and the fraction of routes with over ten minutes of summed lateness to measure that gain.

## Continue current-revealed PPO and test decoder clipping

The two job arrays use seeds 0–2, the same 100-epoch training budget per seed and the same generated validation sets. Both use revealed encoding for the actor and its current greedy baseline, 50 customers, 12,800 training instances per epoch, batch size 256, four PPO passes and Adam at 0.0001.

- `revealed-ppo-continue.sh` resumes the three raw-score seeds from `baseline/26513824` at `epoch-39.pt`, restoring the optimizer as well as the actor. It trains epochs 40–99. For `raw-100`, it selects the best checkpoint across both parts of training by mean validation objective. It also evaluates the original `raw-40` winners and the two greedy benchmarks.
- `revealed-ppo-clipped.sh` trains three policies from scratch with `10 × tanh(score)` for all 100 epochs. It uses the same initialization seeds, per-epoch data seeds and validation rule as the raw arm.

Both arrays score their selected checkpoints using recursive greedy dispatch on the fresh dataset seed **26413**, with 300 routes in each of the six location/DoD cells. Test cost is distance plus summed service-start lateness. The new files were generated locally and use the same distributions as seed 26412.

Sync the checkout, then upload the prepared data from the local repository. [HEC login details](https://lancaster-hec.readthedocs.io/en/latest/login.html)

```bash
scp -r artifacts/revealed-ppo/data/26413 trainer1@wayland-2022.hec.lancaster.ac.uk:
```

From your **HEC home directory**, stage the data and submit both arrays. Each task requests one GPU by count on `astro`. [HEC GPU guide](https://lancaster-hec.readthedocs.io/en/latest/gpu.html)

```bash
cp -R 26413 "$global_storage/learning-pdtrp/artifacts/revealed-ppo/data/"
cp "$global_storage/learning-pdtrp/experiments/revealed-ppo/revealed-ppo-continue.sh" .
cp "$global_storage/learning-pdtrp/experiments/revealed-ppo/revealed-ppo-clipped.sh" .
sbatch revealed-ppo-continue.sh
sbatch revealed-ppo-clipped.sh
```

Logs are in `~/revealed-continue.ARRAY_ID_SEED.out` and `~/revealed-clipped.ARRAY_ID_SEED.out`. Results are under `artifacts/revealed-ppo/continuation/ARRAY_ID/` and `artifacts/revealed-ppo/clipped/ARRAY_ID/` in the HEC checkout. After both arrays finish, replace the two job-ID placeholders to write `metrics.csv` and `paired.csv` in the continuation directory.

```bash
module add miniforge
cd "$global_storage/learning-pdtrp"
.venv/bin/python experiments/revealed-ppo/summarize_continuation.py \
    artifacts/revealed-ppo/continuation/CONTINUATION_JOB_ID \
    artifacts/revealed-ppo/clipped/CLIPPED_JOB_ID
```

In `paired.csv`, compare `raw-100` with `raw-40` for the gain from extending training, then compare `clipped-100` with `raw-100` for the decoder effect at the matched budget. Negative mean change favors the candidate. `selection.json` identifies the epoch behind each evaluation.

### Greedy benchmark settings

Both benchmarks use the 128-dimensional, three-layer, fully connected Transformer, time-window slack, capacity-aware action lookahead and `10 × tanh(score)`. They train with full-graph PPO and a snapshot greedy rollout baseline, then dispatch greedily with only revealed information at evaluation.

| Benchmark | Training schedule | Mean greedy cost on seed 26412 |
|---|---|---:|
| Full-graph PPO, array `26442619` | 200 epochs from scratch on 50 customers, Adam at 0.0001 | 18.05 |
| Capacity-aware reference, arrays `26338569` and `26342957` | Warm-started from the best checkpoints of 300-epoch mixed-size (20–50 customers) full-graph PPO runs in array `26218688`. Fine-tuned for 100 epochs on 50 customers with capacity-aware lookahead and Adam at 0.00005. | 17.25 |

## Current actor as the greedy PPO baseline

After syncing the updated checkout, run these commands from your HEC home directory. The job reuses the six uploaded datasets in `data/26412` and the raw-score checkpoints in `raw/26479898`, both under `$global_storage/learning-pdtrp/artifacts/revealed-ppo/`.

```bash
cp "$global_storage/learning-pdtrp/experiments/revealed-ppo/revealed-ppo-baseline.sh" .
sbatch revealed-ppo-baseline.sh
```

Each array task handles one seed (0, 1 or 2) on one GPU on `astro`. The actor uses revealed-customer encoding and raw decoder scores in every arm. Only the way PPO obtains the greedy route cost for its advantage changes.

| Training baseline | Weights used for the greedy route | Customers visible to its encoder |
|---|---|---|
| `rollout` (archived control) | Snapshot promoted after a paired test on separate baseline instances | Full graph |
| `current-full` | Actor that sampled this PPO collection group | Full graph |
| `current-revealed` | Actor that sampled this PPO collection group | Revealed customers |

For both new arms, PPO samples a route and greedily decodes the same training instance, including the same realized service times. It computes `greedy cost − sampled cost` once before the first optimizer step for the group. All four PPO passes reuse that advantage. A sampled route gets positive advantage when it improves on the greedy route. The revealed greedy baseline updates its encoder inputs as calls arrive. The full baseline can use unannounced customers in its embeddings, although its dispatcher can only select available actions.

Both new arms train from scratch for 40 epochs of 12,800 routes per seed (512,000 total per run). They share model initialization seeds, per-epoch training instances, optimizer settings and the original validation rule. Recursive greedy validation every two epochs selects the checkpoint. The archived control ran for 200 epochs, but its winning checkpoints occurred at zero-based epochs 15, 15 and 3. These are also the checkpoints that won within the first 40 epochs. The launcher verifies the archived digest and selection window, then evaluates the control and both new checkpoints afresh on all 1,800 routes using greedy dispatch, zero search candidates and one evaluator process.

Logs appear in `~/revealed-baseline.ARRAY_ID_SEED.out`. Results appear in `$global_storage/learning-pdtrp/artifacts/revealed-ppo/baseline/ARRAY_ID/seed-SEED/`. Each seed writes the following results.

- `paired.csv` reports candidate minus control cost for each location and DoD, and across all 1,800 routes. Negative values favor the candidate. Compare `current-full` against `rollout` for the effect of refreshing the weights, then `current-revealed` against `current-full` for the effect of hiding future customers. The third comparison gives the combined effect.
- `metrics.csv` includes mean and p95 cost, distance, lateness and decision latency. Each new model's `history.csv` records sampled cost, baseline cost, the fraction of routes with positive advantage, sampled relative entropy and validation costs. A falling fraction of positive advantages together with near-zero entropy can indicate that sampled and greedy routes have converged. Inspect validation and test cost to judge whether that convergence helped.
- Use the three per-seed overall cost changes as the training replicates. If the revealed baseline improves on the control consistently, compare its absolute greedy cost with the prior clipped revealed PPO result (54.27) before extending training. The clipped result sets the performance threshold for this decoder experiment.

## Raw decoder scores for greedy revealed PPO

After syncing this checkout to the HEC, run these two commands from your HEC home directory.

```bash
cp "$global_storage/learning-pdtrp/experiments/revealed-ppo/revealed-ppo-raw.sh" .
sbatch revealed-ppo-raw.sh
```

Array tasks 0–2 each train one revealed PPO policy from scratch with `--tanh_clipping 0`. The decoder feeds its raw scores to the masked softmax. This tests removal of the entire `10 × tanh` transform, including its factor of ten near zero. PPO still samples actions during training and uses the same clipped probability-ratio objective as before. Each seed gets the same initialization procedure, epoch data seeds, 200 × 12,800 instances, four update passes, and recursive greedy validation rule as its clipped counterpart in training array `26442619`.

Each task then evaluates its best-validation checkpoint with greedy dispatch on all 1,800 instances in the existing `data/26412` directory. It compares these routes with the same seed and sample IDs from the clipped revealed policies in `evaluation/26469992`. Both directories are under `$global_storage/learning-pdtrp/artifacts/revealed-ppo/`. The script verifies the test set against the archived checksums before training. The three tasks each request one GPU by count on `astro`. [HEC GPU guide](https://lancaster-hec.readthedocs.io/en/latest/gpu.html)

Logs are in `~/revealed-raw.ARRAY_ID_SEED.out`. Results are in `$global_storage/learning-pdtrp/artifacts/revealed-ppo/raw/ARRAY_ID/seed-SEED/`. Each log ends with the paired mean greedy costs. Each seed directory contains the following files.

- `paired.csv` gives raw minus clipped cost, percentage change, and wins/ties/losses for each location/DoD and for all 1,800 routes. Negative change favors raw scores. Treat the three seeds as three training replicates.
- `metrics.csv` gives mean and p95 cost, distance, mean lateness, number of routes over ten minutes late, and route and decision timing for both decoders. GPU models are recorded in the evaluation manifests.
- `models/*/*/history.csv` records validation cost, PPO approximate KL, clip fraction and replay error through the final epoch. Inspect these alongside the selected epoch in `best-validation.json` to see whether late training remained stable. Each epoch also records `ppo_sampled_relative_entropy`, the mean sampled negative log probability divided by the log of the number of legal actions at that decision. It uses the first collection batch and counts only active decisions with a choice (`ppo_entropy_decisions`). Values near one suggest roughly uniform sampling, and values near zero suggest nearly deterministic choices. Sampling noise can take the estimate above one. `candidates-0/` contains the per-route results. The evaluation manifest now records the loaded decoder's `tanh_clipping` value.

On this benchmark the prior three-seed mean greedy costs were 54.27 for clipped revealed PPO, 18.05 for full-graph PPO and 17.25 for the capacity-aware reference. The comparison reuses a previously inspected benchmark so the route-level differences are directly comparable. Confirm any chosen configuration on a fresh dataset seed before treating the gain as a final performance estimate.

## Original clipped experiment — one-time setup

Sync the updated checkout, including `experiments/revealed-ppo/` and `tests/`, to `$global_storage/learning-pdtrp` on the HEC.

From the **local checkout**, upload the prepared test data to your HEC home directory. Substitute your HEC username in the transfer command. [HEC login details](https://lancaster-hec.readthedocs.io/en/latest/login.html)

```bash
scp -r artifacts/revealed-ppo/data/26412 username@wayland-2022.hec.lancaster.ac.uk:
```

From **`$HOME` on the HEC**, install the launchers, stage the data, and verify the six test files. Each checksum should report `OK`.

```bash
cp "$global_storage/learning-pdtrp"/experiments/revealed-ppo/revealed-ppo-*.sh .
mkdir -p "$global_storage/learning-pdtrp/artifacts/revealed-ppo/data"
cp -R 26412 "$global_storage/learning-pdtrp/artifacts/revealed-ppo/data/"
(cd "$global_storage/learning-pdtrp/artifacts/revealed-ppo/data/26412" && sha256sum -c evaluation-inputs.sha256)
```

Training generates fresh instances each epoch. The uploaded directory is used only for evaluation. It contains 300 instances per combination of location family (uniform or ORTEC coordinates) and DoD (0.2, 0.5 or 0.8), for 1,800 instances in total. The directory name `26412` is the dataset seed.

## Submit from your HEC home directory

**1. Run the pilot.** This checks the PPO tests and trains the revealed policy for one epoch at seed 0.

```bash
sbatch revealed-ppo-pilot.sh
```

The pilot prints its training history to `~/revealed-pilot.JOB_ID.out`. Check `ppo_first_replay_max_abs_error`, `peak_gpu_allocated_bytes`, and `epoch_seconds`. Each production run has 24 hours for 200 epochs, an average budget of 432 seconds per epoch including startup and validation. Allow timing margin for either an L40 or an L40S. All three launchers request one GPU by count on `astro`. [HEC GPU queues and limits](https://lancaster-hec.readthedocs.io/en/latest/gpu.html)

**2. Train the six policies.** Submit after checking the pilot timing.

```bash
sbatch revealed-ppo-train.sh
```

Tasks 1–3 train full-graph seeds 0–2. Tasks 4–6 train revealed-customer seeds 0–2. Logs are in `~/revealed-train.ARRAY_ID_TASK.out`, with the array job number and task number filled in by Slurm. Checkpoints and histories are under `$global_storage/learning-pdtrp/artifacts/revealed-ppo/training/ARRAY_ID/`. The pilot has its own output directory.

**3. Evaluate after all six training tasks finish successfully.**

```bash
sbatch revealed-ppo-evaluate.sh
```

Evaluation uses the training array recorded at `training/production` and pins that array for all nine tasks. Tasks 1–6 use the six new best-validation checkpoints. Tasks 7–9 use the existing capacity-aware checkpoints from arrays 26338569 (seed 0) and 26342957 (seeds 1 and 2) under `artifacts/training-finetune/`. Each task verifies the uploaded files, then evaluates the same checkpoint and sample indices with greedy dispatch and with unweighted top-two rollout plus a legal depot return. Both modes see only revealed customers.

Evaluation logs are in `~/revealed-eval.ARRAY_ID_TASK.out`. Per-route results and decision timings are under `$global_storage/learning-pdtrp/artifacts/revealed-ppo/evaluation/ARRAY_ID/`.

## Reading the results

After evaluation completes, replace `EVAL_JOB_ID` with the evaluation array job number. The command writes both CSVs in that array’s results directory.

```bash
module add miniforge
"$global_storage/learning-pdtrp/.venv/bin/python" \
    "$global_storage/learning-pdtrp/experiments/revealed-ppo/summarize.py" \
    "$global_storage/learning-pdtrp/artifacts/revealed-ppo/evaluation/EVAL_JOB_ID"
```

If the archived reference checkpoints are unavailable but tasks 1–6 succeeded, append `--without-reference` to the summary command to report the from-scratch comparison.

`metrics.csv` reports mean objective and distance, mean total lateness, routes over 10 minutes of summed lateness, p95 objective, route wall time, and pooled p95 decision latency, by seed, method, width, and location/DoD. Rows with location `all` pool all six cells for one seed.

`paired.csv` gives per-seed changes in mean objective, relative changes, and paired wins/ties/losses (absolute tie tolerance 0.00001). Negative changes favor the candidate. Compare full versus revealed at width zero for the learned greedy policy, repeat at width two for the deployed method, and compare widths within each arm for the incremental value of search. The full/2 versus revealed/0 comparison measures how much of the control's search gain the new greedy actor recovers. Each training seed sees the same 1,800 test instances.
