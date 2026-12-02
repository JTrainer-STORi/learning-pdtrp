source experiments/revealed-ppo/select-uniform-baseline-case.sh

exec srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
    python -u evaluate_msa_ortools.py "${EVAL_ARGS[@]}" \
    --dod "$DOD" --scenarios "$SCENARIOS" --workers "$SCENARIOS" --seed 0 \
    --n-subregions 1 --time-window-scenario wide --service-times-mean 3 --service-times-var 5 \
    --solve-seconds "$SOLVE_SECONDS" --output "$OUT/results.json"
