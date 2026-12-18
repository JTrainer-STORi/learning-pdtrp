import os
import csv
import json
import shutil
import time
from itertools import islice
from tqdm import tqdm
import torch
import math
import numpy as np
import tempfile
import wandb

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from torch.utils.data import DataLoader, RandomSampler
from torch.nn import DataParallel

from utils.log_utils import log_values, update_anim
from utils.data_utils import BatchedRandomSampler, dataset_to_input
from utils import move_to, count_trailing_zeros
from utils.training_data import make_training_dataset, training_epoch_seed
from utils.ppo_credit import DecisionCosts


def get_inner_model(model):
    return model.module if isinstance(model, DataParallel) else model


def set_decode_type(model, decode_type):
    if isinstance(model, DataParallel):
        model = model.module
    model.set_decode_type(decode_type)


def should_run_periodic(epoch, every, epoch_start, n_epochs):
    """Return whether periodic work is due, always including the final epoch."""
    is_final_epoch = epoch == epoch_start + n_epochs - 1
    return (epoch + 1) % every == 0 or is_final_epoch


def save_best_validation(model, epoch, metrics, opts):
    """Save inference weights for the lowest equally weighted validation mean.

    Keep this separate from the periodic, resumable epoch checkpoints. The
    .pth extension also keeps directory-based loading's latest-epoch behavior.
    """
    values = {key: value for key, value in metrics.items()
              if key.startswith('val') and key.endswith('_objective')}
    if not values or any(value is None or not math.isfinite(value) for value in values.values()):
        return False
    score = math.fsum(values.values()) / len(values)
    metadata_path = os.path.join(opts.save_dir, 'best-validation.json')
    if os.path.isfile(metadata_path):
        with open(metadata_path) as handle:
            previous = json.load(handle)
        if score >= previous['mean_validation_objective']:
            return False
    selection = {
        'epoch': epoch,
        'mean_validation_objective': score,
        'validation_objectives': values,
        'validation_seed': opts.validation_seed,
        'rule': 'minimum_unweighted_mean_validation_objective',
        'checkpoint': 'best-validation.pth',
    }
    torch.save({'model': get_inner_model(model).state_dict(), 'epoch': epoch,
                'validation': selection}, os.path.join(opts.save_dir, selection['checkpoint']))
    with open(metadata_path, 'w') as handle:
        json.dump(selection, handle, indent=2)
        handle.write('\n')
    print('Saved best validation model at epoch {}: {:.6f}'.format(epoch, score))
    return True


def validate(model, dataset, problem, opts):
    # Validate
    print(f'\nValidating on {dataset.size} samples from {dataset.filename}...')      
    cost, info = rollout(model, dataset, opts)

    # Generated validation sets intentionally have no reference solution. They
    # still provide a stable held-out policy-cost signal without requiring
    # research datasets to be bundled with the package.
    if 'tour_nodes' not in dataset[0]:
        print('Validation average cost: {:.3f} +- {:.3f}'.format(
            cost.mean(), torch.std(cost)))
        unavailable = torch.tensor(float('nan'))
        return cost.mean(), unavailable, unavailable, cost.argmin(), cost.argmax()

    gt_cost, info = rollout_groundtruth(problem, dataset, opts)
    opt_gap = (((cost/gt_cost) - 1) * 100)
    
    print('Validation groundtruth cost: {:.3f} +- {:.3f}'.format(
        gt_cost.mean(), torch.std(gt_cost)))
    print('Validation average cost: {:.3f} +- {:.3f}'.format(
        cost.mean(), torch.std(cost)))
    print('Validation optimality gap: {:.3f}% +- {:.3f}'.format(
        opt_gap.mean(), torch.std(opt_gap)))
    
    model_best = opt_gap.argmax()
    model_worst = opt_gap.argmin()

    return cost.mean(), opt_gap.mean(), gt_cost.mean(), model_best, model_worst


def rollout(model, dataset, opts):
    # Put in greedy evaluation mode!
    set_decode_type(model, "greedy")
    model.eval()
    if opts.val_batch_size == 1:
        mode = opts.eval_mode
    else:
        mode='masked'
    def eval_model_bat(bat):
        input = dataset_to_input(bat, opts.problem, opts.device)
        with torch.no_grad():
            cost, _, info = model(input, mode=mode)
        return cost, info
    
    costs = []
    infos = []
    
    for bat in tqdm(
            DataLoader(dataset, batch_size=opts.val_batch_size, shuffle=False, num_workers=opts.num_workers), 
            disable=opts.no_progress_bar, ascii=True
        ):
        cost, info = eval_model_bat(bat)
        costs.append(cost)
        if info:
            infos.append(info)

    return torch.cat(costs, 0), infos

def rollout_baseline(model, dataset, opts, mode):
        # Put in greedy evaluation mode!
    set_decode_type(model, "greedy")
    model.eval()
    def eval_model_bat(bat):
        input = dataset_to_input(bat, opts.problem, opts.device)
        with torch.no_grad():
            cost, _, info = model(input, mode=mode)
        return cost, info
    
    costs = []
    infos = []
    
    for bat in tqdm(
            DataLoader(dataset, batch_size=opts.rollout_batch_size, shuffle=False, num_workers=opts.num_workers), 
            disable=opts.no_progress_bar, ascii=True
        ):
        cost, info = eval_model_bat(bat)
        costs.append(cost)
        if info:
            infos.append(info)

    return torch.cat(costs, 0), infos

def rollout_groundtruth(problem, dataset, opts):
    if opts.problem == 'pdctrp':
        costs = []
        infos = []
        for bat in DataLoader(
                dataset, batch_size=opts.val_batch_size, shuffle=False, num_workers=opts.num_workers):
    
            cost, info = problem.get_costs({'loc': move_to(bat['all_nodes'], opts.device), 'distance_matrix': move_to(bat['distance_matrix'], opts.device), 'demand': move_to(bat['demand'], opts.device), 'vehicle_capacity': move_to(bat['vehicle_capacity'], opts.device)}, move_to(bat['tour_nodes'], opts.device))
            costs.append(cost)
            if info:
                infos.append(info)
        return torch.cat(costs, 0), infos
    if opts.problem == 'pdtrp':
        costs = []
        infos = []
        for bat in DataLoader(
                dataset, batch_size=opts.val_batch_size, shuffle=False, num_workers=opts.num_workers):
            
            cost, info = problem.get_costs({'loc': move_to(bat['all_nodes'], opts.device), 'distance_matrix': move_to(bat['distance_matrix'], opts.device)}, move_to(bat['tour_nodes'], opts.device))
            costs.append(cost)
            if info:
                infos.append(info)
        return torch.cat(costs, 0), infos
    elif opts.problem == 'pdtrptw':
        costs = []
        infos = []
        for bat in DataLoader(
                dataset, batch_size=opts.val_batch_size, shuffle=False, num_workers=opts.num_workers):
            
            cost, info = problem.get_costs({'loc': move_to(bat['all_nodes'], opts.device), 'window_ends': move_to(bat['window_ends'], opts.device), 'distance_matrix': move_to(bat['distance_matrix'], opts.device)}, move_to(bat['tour_nodes'], opts.device), move_to(bat['visit_times'], opts.device), move_to(bat['gamma'], opts.device), move_to(bat['theta'], opts.device))
            costs.append(cost)
            if info:
                infos.append(info)
        return torch.cat(costs, 0), infos
    elif opts.problem == 'pdctrptw':
        costs = []
        infos = []
        for bat in DataLoader(
                dataset, batch_size=opts.val_batch_size, shuffle=False, num_workers=opts.num_workers):
            
            cost, info = problem.get_costs({'loc': move_to(bat['all_nodes'], opts.device), 'window_ends': move_to(bat['window_ends'], opts.device), 'distance_matrix': move_to(bat['distance_matrix'], opts.device), 'demand': move_to(bat['demand'], opts.device), 'vehicle_capacity': move_to(bat['vehicle_capacity'], opts.device)}, move_to(bat['tour_nodes'], opts.device), move_to(bat['visit_times'], opts.device), move_to(bat['gamma'], opts.device), move_to(bat['theta'], opts.device))
            costs.append(cost)
            if info:
                infos.append(info)
        return torch.cat(costs, 0), infos


def clip_grad_norms(param_groups, max_norm=math.inf):
    """Clips the norms for all param groups to max_norm and returns gradient norms before clipping
    """
    grad_norms = [
        torch.nn.utils.clip_grad_norm_(
            group['params'],
            max_norm if max_norm > 0 else math.inf,  # Inf so no clipping but still call to calc
            norm_type=2
        )
        for group in param_groups
    ]
    grad_norms_clipped = [min(g_norm, max_norm) for g_norm in grad_norms] if max_norm > 0 else grad_norms
    return grad_norms, grad_norms_clipped


def train_epoch(model, optimizer, baseline, lr_scheduler, epoch, val_datasets, problem, tb_logger, wandb_run, opts,
                *, training_dataset_factory=make_training_dataset):
    print("\nStart train epoch {}, lr={} for run {}".format(epoch, optimizer.param_groups[0]['lr'], opts.run_name))
    step = epoch * (opts.epoch_size // opts.batch_size)
    start_time = time.time()
    if opts.use_cuda:
        torch.cuda.synchronize(opts.device)
        torch.cuda.reset_peak_memory_stats(opts.device)

    if not opts.no_tensorboard:
        tb_logger.add_scalar('learnrate_pg0', optimizer.param_groups[0]['lr'], step)
    if not opts.no_wandb:
        wandb_run.log({'learnrate_pg0': optimizer.param_groups[0]['lr']}, step=step)

    # Generate new training data for each epoch
    phase_started = time.time()
    train_dataset = training_dataset_factory(problem, opts, epoch)
    data_generation_seconds = time.time() - phase_started
    phase_started = time.time()
    train_dataset = baseline.wrap_dataset(train_dataset)
    if opts.use_cuda:
        torch.cuda.synchronize(opts.device)
    baseline_precompute_seconds = time.time() - phase_started
    phase_started = time.time()
    train_dataloader = DataLoader(
        train_dataset, batch_size=opts.batch_size, shuffle=False, num_workers=opts.num_workers)

    # Put model in train mode!
    model.train()
    optimizer.zero_grad()
    set_decode_type(model, "sampling") # This differs from the sampling decoding in the actual paper.

    ppo_metrics = {}
    if getattr(opts, 'training_algorithm', 'reinforce') == 'ppo':
        ppo_metrics = train_ppo_epoch(model, optimizer, baseline, train_dataloader, opts, epoch=epoch)
    elif opts.profiler:
        with torch.profiler.profile(
            schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
            on_trace_ready=torch.profiler.tensorboard_trace_handler('./logs/profile'),
            record_shapes=True,
            profile_memory=True,
            with_stack=True
        ) as prof:
            for batch_id, batch in enumerate(tqdm(train_dataloader, disable=opts.no_progress_bar, ascii=True)):
                prof.step()
                train_batch(
                    model,
                    optimizer,
                    baseline,
                    epoch,
                    batch_id,
                    step,
                    batch,
                    tb_logger,
                    wandb_run,
                    opts,
                    num_batches=len(train_dataloader),
                )

                step += 1
    else:
        for batch_id, batch in enumerate(tqdm(train_dataloader, disable=opts.no_progress_bar, ascii=True)):
                train_batch(
                    model,
                    optimizer,
                    baseline,
                    epoch,
                    batch_id,
                    step,
                    batch,
                    tb_logger,
                    wandb_run,
                    opts,
                    num_batches=len(train_dataloader),
                )

                step += 1
    
    lr_scheduler.step()

    if opts.use_cuda:
        torch.cuda.synchronize(opts.device)
    optimization_seconds = time.time() - phase_started
    epoch_duration = time.time() - start_time
    print("Finished epoch {}, took {} s".format(epoch, time.strftime('%H:%M:%S', time.gmtime(epoch_duration))))

    phase_started = time.time()
    if (opts.checkpoint_epochs != 0 and epoch % opts.checkpoint_epochs == 0) or epoch == opts.epoch_start + opts.n_epochs - 1:
        print('Saving model and state...')
        torch.save(
            {
                'model': get_inner_model(model).state_dict(),
                'optimizer': optimizer.state_dict(),
                'rng_state': torch.get_rng_state(),
                'numpy_rng_state': np.random.get_state(),
                'cuda_rng_state': torch.cuda.get_rng_state_all(),
                'baseline': baseline.state_dict()
            },
            os.path.join(opts.save_dir, 'epoch-{}.pt'.format(epoch))
        )
    checkpoint_seconds = time.time() - phase_started

    save_validation_milestone = epoch + 1 in getattr(opts, 'best_validation_milestones', ())
    should_validate = save_validation_milestone or should_run_periodic(
        epoch, opts.val_every, opts.epoch_start, opts.n_epochs
    )
    if not should_validate:
        print("Skipping validation at epoch {} (validation interval: {})".format(epoch, opts.val_every))

    metrics = {
        'epoch': epoch,
        'training_instances': opts.epoch_size,
        'epoch_data_seed': training_epoch_seed(opts, epoch),
        'train_seconds': epoch_duration,
        'data_generation_seconds': data_generation_seconds,
        'baseline_precompute_seconds': baseline_precompute_seconds,
        'optimization_seconds': optimization_seconds,
        'checkpoint_seconds': checkpoint_seconds,
    }
    metrics.update(ppo_metrics)
    metrics.update({f'val{index + 1}_objective': None for index in range(len(val_datasets))})
    phase_started = time.time()
    for val_idx, val_dataset in enumerate(val_datasets if should_validate else []):
        avg_reward, avg_opt_gap, avg_gt_cost, model_worst, model_best = validate(model, val_dataset, problem, opts)
        metrics[f'val{val_idx + 1}_objective'] = float(avg_reward)
        if not opts.no_tensorboard:
            tb_logger.add_scalar('val{}/avg_reward'.format(val_idx+1), avg_reward, step)
            tb_logger.add_scalar('val{}/opt_gap'.format(val_idx+1), avg_opt_gap, step)
            tb_logger.add_scalar('val{}/avg_gt_cost'.format(val_idx+1), avg_gt_cost, step)
        if not opts.no_wandb:
            # do a single rollout with the model to get a tour
            if not opts.no_videos and 'tour_nodes' in val_dataset[0]:
                for i in [model_best, model_worst]:
                    print(f"Logging videos for validation dataset {val_idx + 1}, sample {i} (model {'best' if i == model_best else 'worst'})")
                    for j in range(2):
                        dataset_instance = val_dataset.__getitem__(i)
                        input_instance = dataset_to_input(dataset_instance, opts.problem, opts.device)
                        fig, ax = plt.subplots()
                        if j == 0: # use the model
                            set_decode_type(model, "greedy")
                            model.eval()
                            with torch.no_grad():
                                _, _, _, pi, visit_times = model(input_instance, return_pi=True, return_times=True, mode='recursive')
                                anim = FuncAnimation(fig, update_anim(opts.problem, input_instance, fig, ax, pi=pi, visit_times=visit_times, dimension_scale=opts.dimension_scale), frames=len(visit_times.squeeze()), blit=False)
                                with tempfile.TemporaryDirectory() as tmpdir:
                                    video_path = os.path.join(tmpdir, 'validation.mp4')
                                    anim.save(video_path, writer='ffmpeg', fps=2)

                                    # Log the video to wandb
                                    if i == model_best:
                                        wandb.log({"videos_val{}/model_best/model".format(val_idx + 1): wandb.Video(video_path, format="mp4")}, step=step)
                                    else:
                                        wandb.log({"videos_val{}/model_worst/model".format(val_idx + 1): wandb.Video(video_path, format="mp4")}, step=step)
                        else: # use the baseline 
                            # remove any padding from the baseline
                            padding = count_trailing_zeros(dataset_instance['tour_nodes'])
                            tour = dataset_instance['tour_nodes'][:-padding] if padding > 0 else dataset_instance['tour_nodes']
                            visit_times = dataset_instance['visit_times'][:-(padding - 1)] if padding > 1 else dataset_instance['visit_times']
                            anim = FuncAnimation(fig, update_anim(opts.problem, input_instance, fig, ax, pi=move_to(tour, opts.device), visit_times=move_to(visit_times, opts.device), dimension_scale=opts.dimension_scale), frames=len(visit_times), blit=False)

                            with tempfile.TemporaryDirectory() as tmpdir:
                                video_path = os.path.join(tmpdir, 'validation.mp4')
                                anim.save(video_path, writer='ffmpeg', fps=2)

                                # Log the video to wandb
                                if i == model_best:
                                    wandb.log({"videos_val{}/model_best/baseline".format(val_idx + 1): wandb.Video(video_path, format="mp4")}, step=step)
                                else:
                                    wandb.log({"videos_val{}/model_worst/baseline".format(val_idx + 1): wandb.Video(video_path, format="mp4")}, step=step)
                        plt.close('all')
            wandb_run.log({
                'val{}/avg_reward'.format(val_idx+1): avg_reward,
                'val{}/opt_gap'.format(val_idx+1): avg_opt_gap,
                'val{}/avg_gt_cost'.format(val_idx+1): avg_gt_cost
            }, step=step)
                
    if opts.use_cuda:
        torch.cuda.synchronize(opts.device)
    metrics['validation_seconds'] = time.time() - phase_started
    if getattr(opts, 'save_best_validation', False) and should_validate:
        phase_started = time.time()
        save_best_validation(model, epoch, metrics, opts)
        if save_validation_milestone:
            stem = f'best-validation-through-{epoch + 1}'
            with open(os.path.join(opts.save_dir, 'best-validation.json')) as handle:
                selection = json.load(handle)
            shutil.copyfile(os.path.join(opts.save_dir, selection['checkpoint']),
                            os.path.join(opts.save_dir, f'{stem}.pth'))
            selection['checkpoint'] = f'{stem}.pth'
            with open(os.path.join(opts.save_dir, f'{stem}.json'), 'w') as handle:
                json.dump(selection, handle, indent=2)
                handle.write('\n')
        metrics['checkpoint_seconds'] += time.time() - phase_started
    phase_started = time.time()
    baseline.epoch_callback(model, epoch)
    if opts.use_cuda:
        torch.cuda.synchronize(opts.device)
    metrics['baseline_update_seconds'] = time.time() - phase_started
    metrics['epoch_seconds'] = time.time() - start_time
    metrics['peak_gpu_allocated_bytes'] = (
        torch.cuda.max_memory_allocated(opts.device) if opts.use_cuda else 0
    )
    history_path = os.path.join(opts.save_dir, 'history.csv')
    write_header = not os.path.exists(history_path)
    with open(history_path, 'a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics))
        if write_header:
            writer.writeheader()
        writer.writerow(metrics)


def ppo_policy_loss(new_log_p, old_log_p, advantage, active, clip):
    """Use per-action ratios and the same per-route weighting as REINFORCE."""
    log_ratio = (new_log_p - old_log_p).masked_fill(~active, 0)
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    if advantage.ndim == 1:
        advantage = advantage[:, None]
    surrogate = torch.minimum(ratio * advantage, clipped * advantage)
    loss = -surrogate.masked_fill(~active, 0).sum(dim=1).mean()
    with torch.no_grad():
        approx_kl = ((ratio - 1) - log_ratio).sum()
        clipped_count = ((ratio != clipped) & active).sum()
    return loss, torch.stack((approx_kl, clipped_count, active.sum()))


def train_ppo_epoch(model, optimizer, baseline, dataloader, opts, epoch=0):
    batches = iter(tqdm(dataloader, disable=opts.no_progress_bar, ascii=True))
    collection_seconds = 0.0
    update_seconds = 0.0
    optimizer_updates = 0
    diagnostics = torch.zeros(3, device=opts.device)
    learned = opts.baseline == 'learned'
    credit = getattr(opts, 'ppo_credit', 'route')
    per_decision = credit != 'route'
    label_rollouts = credit == 'rollout'
    if label_rollouts:
        teacher_rng = np.random.default_rng(np.random.SeedSequence([opts.seed, epoch, 203]))
    teacher_pairs = teacher_updates = 0
    teacher_loss_total = torch.zeros((), device=opts.device)
    route_totals = torch.zeros(3, device=opts.device, dtype=torch.float64)
    route_count = 0
    baseline_losses = torch.zeros((), device=opts.device)

    for group_start in range(0, len(dataloader), opts.ppo_rollout_batches):
        started = time.perf_counter()
        rollout_group = []
        # Keep the behavior weights fixed for the whole rollout group.
        with torch.no_grad():
            for batch in islice(batches, opts.ppo_rollout_batches):
                data, baseline_cost = baseline.unwrap_batch(batch)
                inputs = dataset_to_input(data, opts.problem, opts.device)
                mode = 'revealed' if getattr(opts, 'ppo_encoding', 'full') == 'revealed' else 'masked'
                extras = {}
                if per_decision:
                    observer = DecisionCosts(inputs, label_rollouts)
                    extras['decision_observer'] = observer
                rollout = model(inputs, mode=mode, record_decisions=True, return_baseline_features=learned, **extras)
                cost, old_log_p, trace = rollout[:3]
                if group_start == 0 and not rollout_group:
                    # Estimate entropy from the sampled actions before any updates this epoch.
                    legal = (~trace.mask).sum(dim=-1)
                    choices = trace.active & (legal > 1)
                    entropy_decisions = choices.sum().item()
                    relative_entropy = None
                    if entropy_decisions:
                        relative_entropy = (-old_log_p[choices] / legal[choices].log()).mean().item()
                value_targets = pairs = None
                if per_decision:
                    features, remaining = observer.targets()
                    predictions = baseline.predict(features)
                    advantage = predictions - remaining
                    baseline_cost = predictions[:, 0]
                    value_targets = features, remaining
                    if label_rollouts:
                        pairs = observer.rollout_pairs(model, inputs, trace, teacher_rng, opts.skew_version == 2)
                        if pairs is not None:
                            teacher_pairs += pairs[0].numel()
                elif learned:
                    baseline_cost, _ = baseline.eval(rollout[3], cost, inputs['all_nodes'].size(1) - 1)
                elif baseline_cost is None:
                    baseline_cost, _ = baseline.eval(inputs, cost)
                else:
                    baseline_cost = move_to(baseline_cost, opts.device)
                route_advantage = baseline_cost - cost
                if not per_decision:
                    advantage = route_advantage
                rollout_group.append((inputs, old_log_p, advantage, trace, cost, value_targets, pairs))
                route_totals += torch.stack((cost.sum(), route_advantage.sum(), (route_advantage > 0).sum()))
                route_count += cost.numel()
        if opts.use_cuda:
            torch.cuda.synchronize(opts.device)
        collection_seconds += time.perf_counter() - started

        started = time.perf_counter()
        for _ in range(opts.ppo_update_epochs):
            # Shuffle complete batches. Variable sizes and normalization make
            # the original batch grouping part of the policy evaluation.
            for index in torch.randperm(len(rollout_group)).tolist():
                inputs, old_log_p, advantage, trace, cost, value_targets, pairs = rollout_group[index]
                replay = model.score_decisions(inputs, trace, return_baseline_features=learned)
                new_log_p, features = replay if learned else (replay, None)
                if optimizer_updates == 0:
                    # Same behavior weights, before the first optimizer step of this epoch.
                    first_replay_error = (new_log_p.detach() - old_log_p)[trace.active].abs().max().item()
                loss, stats = ppo_policy_loss(new_log_p, old_log_p, advantage, trace.active, opts.ppo_clip)
                if learned:
                    baseline_loss = baseline.loss(features, cost, inputs['all_nodes'].size(1) - 1)
                    baseline_losses += baseline_loss.detach()
                    loss = loss + baseline_loss
                if value_targets is not None:
                    baseline_loss = baseline.loss(*value_targets, trace.active)
                    baseline_losses += baseline_loss.detach()
                    loss = loss + baseline_loss
                if pairs is not None:
                    rows, steps, actions, targets = pairs
                    logits = model.score_action_pairs(inputs, trace, rows, steps, actions)
                    pair_loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 0] - logits[:, 1], targets)
                    teacher_loss_total += pair_loss.detach()
                    teacher_updates += 1
                    loss = loss + pair_loss
                optimizer.zero_grad()
                loss.backward()
                clip_grad_norms(optimizer.param_groups, opts.max_grad_norm)
                optimizer.step()
                diagnostics += stats
                optimizer_updates += 1
        if opts.use_cuda:
            torch.cuda.synchronize(opts.device)
        update_seconds += time.perf_counter() - started

    sampled_cost, advantage_sum, wins = route_totals.tolist()
    approx_kl, clipped_count, decisions = diagnostics.tolist()
    metrics = {
        'optimizer_updates': optimizer_updates,
        'ppo_mean_sampled_cost': sampled_cost / route_count,
        'ppo_mean_baseline_cost': (sampled_cost + advantage_sum) / route_count,
        'ppo_positive_advantage_fraction': wins / route_count,
        'ppo_first_replay_max_abs_error': first_replay_error,
        'ppo_sampled_relative_entropy': relative_entropy,
        'ppo_entropy_decisions': entropy_decisions,
        'ppo_collection_seconds': collection_seconds,
        'ppo_update_seconds': update_seconds,
        'ppo_approx_kl': approx_kl / decisions,
        'ppo_clip_fraction': clipped_count / decisions,
    }
    if learned:
        metrics['learned_baseline_loss'] = baseline_losses.item() / optimizer_updates
    if per_decision:
        metrics['ppo_remaining_cost_loss'] = baseline_losses.item() / optimizer_updates
    if label_rollouts:
        metrics['ppo_rollout_pairs'] = teacher_pairs
        metrics['ppo_rollout_pair_loss'] = teacher_loss_total.item() / max(teacher_updates, 1)
    print('PPO epoch statistics:', metrics)
    return metrics


def train_batch(model, optimizer, baseline, epoch, 
                batch_id, step, batch, tb_logger, wandb_run, opts, num_batches=None):
    
    use_pomo = opts.pomo_batch_size > 1 

    if use_pomo:
        bat = batch
    else:
        # if not using pomo then the baseline can be calculated before passing the input to the model
        bat, bl_val = baseline.unwrap_batch(batch)
        # Optionally move Tensors to GPU
        bl_val = move_to(bl_val, opts.device) if bl_val is not None else None
    

    input = dataset_to_input(bat, opts.problem, opts.device, opts.pomo_batch_size)

    # Evaluate model, get costs and log probabilities
    learned = getattr(opts, 'baseline', None) == 'learned'
    baseline_args = {'return_baseline_features': True} if learned else {}
    rollout = model(input, pomo_batch_size=opts.pomo_batch_size,
                    print_query_times=opts.print_query_times, **baseline_args)
    cost, log_likelihood, info = rollout[:3]

    # Evaluate baseline, get baseline loss if any (only for critic)
    if use_pomo:
        cost_grouped = cost.view(-1, opts.pomo_batch_size)
        baseline_per_batch = cost_grouped.mean(dim=1, keepdim=True)
        bl_val = baseline_per_batch.expand(-1, opts.pomo_batch_size).reshape(-1)
        bl_loss = 0
    elif learned:
        bl_val, bl_loss = baseline.eval(rollout[3], cost, input['all_nodes'].size(1) - 1)
    else:
        bl_val, bl_loss = baseline.eval(input, cost) if bl_val is None else (bl_val, 0)

    # Calculate loss
    reinforce_loss = ((cost - bl_val) * log_likelihood).mean()
    loss = reinforce_loss + bl_loss
    
    # Normalize the last, possibly shorter, group by its actual batch count.
    accumulation_steps = opts.accumulation_steps
    group_start = (batch_id // accumulation_steps) * accumulation_steps
    group_size = (
        min(accumulation_steps, num_batches - group_start)
        if num_batches is not None else accumulation_steps
    )
    loss = loss / group_size

    # Perform backward pass
    loss.backward()
    
    # Clip once per complete group, including the final partial group.
    should_step = (batch_id + 1) % accumulation_steps == 0 or (
        num_batches is not None and batch_id + 1 == num_batches
    )
    if should_step:
        grad_norms = clip_grad_norms(optimizer.param_groups, opts.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()

    # Logging
    if step % int(opts.log_step) == 0:
        if not should_step:
            # Observe intermediate norms without modifying accumulated gradients.
            norms = []
            for group in optimizer.param_groups:
                parameter_norms = [
                    p.grad.detach().norm(2) for p in group['params'] if p.grad is not None
                ]
                norms.append(torch.stack(parameter_norms).norm(2) if parameter_norms else 0.0)
            grad_norms = norms, norms
        log_values(cost, grad_norms, epoch, batch_id, step, log_likelihood, reinforce_loss, bl_loss, tb_logger, wandb_run, opts, info)
