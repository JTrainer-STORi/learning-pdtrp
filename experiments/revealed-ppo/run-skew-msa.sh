source experiments/revealed-ppo/select-skew-baseline-case.sh

SCENARIO_ARGS=(--skew-spatio-temporal-v2)
if [[ $PATTERN == shuffled-calls ]]; then
    SCENARIO_ARGS+=(--shuffle-dynamic-calls)
fi

exec srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
    python -u evaluate_msa_ortools.py "${EVAL_ARGS[@]}" \
    --dod "$DOD" --scenarios "$SCENARIOS" --workers "$SCENARIOS" --seed 0 \
    --time-window-scenario wide --service-times-mean 3 --service-times-var 5 \
    --solve-seconds "$SOLVE_SECONDS" "${SCENARIO_ARGS[@]}" --output "$OUT/results.json"
