# Boston district-prior pilot

Run from the repository root with the Boston road pool staged as in
[the training runbook](README.md).

```bash
PYTHONPATH=. .venv/bin/python experiments/boston-road-ppo/prior_pilot.py
```

The defaults fit each conditional model on 8,192 synthetic training days.
They score 45-minute district forecasts at minutes 60, 120 and 180 on the
192 archived test layouts with 64 futures per observation. Route evaluation
uses the first 48 test days per timing condition, PDTRP and PDTRPTW, and 20
futures per planning decision. `--train-days`, `--test-days`, `--route-days`,
`--forecast-scenarios`, `--route-scenarios`, `--problems`, `--workers` and
`--output` allow smaller runs and independent repeats.

## Forecasts

For a given observed state and scenario seed, the three priors share the same
remaining citywide call slots. The stock profiled and shuffled priors also share
their sampled addresses within each scenario. The conditional model estimates
district call-rank distributions at three levels of simulated day-to-day peak
shift. Its approximate posterior uses advance bookings and the observed prefix
of district marks to update district counts and peak shifts. The fitted district
count distribution is conditioned on five active districts and 50 stops, with
4–14 stops in each active district. Remaining addresses come from the training
split. The shift labels are used during synthetic fitting only. The live model
sees known districts, advance status and observed arrival order.

The stronger timing condition squares the nonflat hourly profiles in districts
in the upper half of the training-road revisit measure. The measure is the
median cross-district round-trip travel time less twice the median within-district
leg time. Sharpening retains 15% uniform background, jitter, and overlapping
profiles. Each day keeps the archived addresses, advance bookings, service
durations and citywide call slots. Each timing family has its own shuffled
comparison, with the same assumed wave strength used under both realisation
arms. The two shuffled arms have identical realised calls.

## Routes

MSA methods replan at the first eligible decision in each hour with at least
two feasible customer districts and unrevealed calls. They use the existing
simulator, nearest-neighbour continuation for PDTRP and window lookahead for
PDTRPTW. The routes also use the same heuristic between planning opportunities.
For PDTRPTW, hypothetical windows follow the Boston window generator and
realised dynamic windows follow the calls in each arm.

The pilot compares the revealed-only heuristic with scenario votes and average
scenario costs. The default MSA candidates are the heuristic's highest-ranked
feasible stop per district. An ablation uses its first three feasible stops.
The heuristic scores replace the actor's scores in this pilot. These results
characterise the dispatch changes under these continuations and planning
opportunities.

## Results

- `forecast-predictions.csv` contains per-district forecast probabilities and
  counts. `forecast-summary.csv` gives Brier score, count RMSE and the paired
  Brier improvement over the stock profiled sampler by forecast clock.
- `test-routes.csv` contains per-day objectives, driving, lateness, elapsed
  finish time, district crossings, action overrides and case fingerprints.
  Route runtimes include within-day shared cached work.
- `route-summary.csv` gives mean and P95 objective and component means.
  `route-effects.csv` gives day-paired objective savings, percentile bootstrap
  intervals, shared decision counts and changes of district, and timing
  interactions against each family's matched shuffled case.
- `decisions.csv` records the selected stops and district at planning
  opportunities. `configuration.json` records the sample sizes, seeds, road-pool
  hash, and which districts had their profiles sharpened.

## Wave-only follow-up

```bash
PYTHONPATH=. .venv/bin/python experiments/boston-road-ppo/district_wave_pilot.py
```

The follow-up uses the `district-waves` generator and isolates the value of
assigning sampled calls to the appropriate districts. Both planners see the
same citywide wave schedule and receive the same sampled addresses and call
times at a shared state. The profiled planner matches as many sampled stops
as possible to slots in their districts' waves. The shuffled planner uses a
random assignment. Both use mean-cost scoring, the same district candidates
and the same heuristics as the earlier route pilot.

An independent bank of 8,192 synthetic training days supplies the citywide
clock and district counts. The bank is conditioned on citywide calls already
heard and on observed district totals. It uses the nearest observed call
sequences among compatible bank draws for clock matching. The address counts
are drawn subject to observed district totals, favouring counts compatible
with the sampled times. The profiled assignment can therefore match most
slots to the correct period while the shared control retains information
about the overall bursts. The planning model receives only visible calls.

The default uses the earlier pilot's route IDs, both problem variants, one
planning opportunity per hour, and 20 scenarios per decision. The earlier
`test-routes.csv` supplies the corresponding stock profiled and shuffled
prior comparisons on the hourly-profile and sharpened overlapping-wave days. The new `route-effects.csv`
reports the direct prior gain separately on profiled and shuffled days,
their difference, and paired changes from the hourly-profile case.
Forecast scores, dispatch decisions and route components are retained in
the result directory, alongside counts of bank fallback queries and
within-wave slot matches.
