import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from scipy.stats import ttest_rel
import copy
from train import rollout, rollout_baseline, get_inner_model, should_run_periodic
from utils.training_data import training_dataset_options


class Baseline(object):

    def wrap_dataset(self, dataset):
        return dataset

    def unwrap_batch(self, batch):
        return batch, None

    def eval(self, input, c):
        raise NotImplementedError("Override this method")

    def get_learnable_parameters(self):
        return []

    def epoch_callback(self, model, epoch):
        pass

    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict):
        pass


class WarmupBaseline(Baseline):

    def __init__(self, baseline, n_epochs=1, warmup_exp_beta=0.8, ):
        super(Baseline, self).__init__()

        self.baseline = baseline
        assert n_epochs > 0, "n_epochs to warmup must be positive"
        self.warmup_baseline = ExponentialBaseline(warmup_exp_beta)
        self.alpha = 0
        self.n_epochs = n_epochs

    def wrap_dataset(self, dataset):
        if self.alpha > 0:
            return self.baseline.wrap_dataset(dataset)
        return self.warmup_baseline.wrap_dataset(dataset)

    def unwrap_batch(self, batch):
        if self.alpha > 0:
            return self.baseline.unwrap_batch(batch)
        return self.warmup_baseline.unwrap_batch(batch)

    def eval(self, input, c):

        if self.alpha == 1:
            return self.baseline.eval(input, c)
        if self.alpha == 0:
            return self.warmup_baseline.eval(input, c)
        v, l = self.baseline.eval(input, c)
        vw, lw = self.warmup_baseline.eval(input, c)
        # Return convex combination of baseline and of loss
        return self.alpha * v + (1 - self.alpha) * vw, self.alpha * l + (1 - self.alpha * lw)

    def epoch_callback(self, model, epoch):
        # Need to call epoch callback of inner model (also after first epoch if we have not used it)
        self.baseline.epoch_callback(model, epoch)
        self.alpha = (epoch + 1) / float(self.n_epochs)
        if epoch < self.n_epochs:
            print("Set warmup alpha = {}".format(self.alpha))

    def state_dict(self):
        # Checkpointing within warmup stage makes no sense, only save inner baseline
        return self.baseline.state_dict()

    def load_state_dict(self, state_dict):
        # Checkpointing within warmup stage makes no sense, only load inner baseline
        self.baseline.load_state_dict(state_dict)


class NoBaseline(Baseline):

    def eval(self, input, c):
        return 0, 0  # No baseline, no loss


class ExponentialBaseline(Baseline):

    def __init__(self, beta):
        super(Baseline, self).__init__()

        self.beta = beta
        self.v = None

    def eval(self, input, c):
        
        if self.v is None:
            v = c.mean()
        else:
            v = self.beta * self.v + (1. - self.beta) * c.mean()

        self.v = v.detach()  # Detach since we never want to backprop
        return self.v, 0  # No loss

    def state_dict(self):
        return {
            'v': self.v
        }

    def load_state_dict(self, state_dict):
        self.v = state_dict['v']


class LearnedBaseline(Baseline):
    """Predict one total cost per instance from the actor's cached encoding."""

    def __init__(self, embedding_dim, device, warmup_epochs, exp_beta, epoch=0):
        # Initializing the predictor must not consume the actor's random stream.
        with torch.random.fork_rng(devices=[]):
            self.predictor = torch.nn.Sequential(
                torch.nn.Linear(embedding_dim, embedding_dim),
                torch.nn.ReLU(),
                torch.nn.Linear(embedding_dim, 1),
            ).to(device)
        self.device = device
        self.warmup = ExponentialBaseline(exp_beta)
        self.warmup_epochs = warmup_epochs
        self.epoch = epoch

    def _prediction_and_loss(self, features, cost, customer_count):
        per_customer = self.predictor(features.detach()).squeeze(-1)
        return per_customer * customer_count, F.mse_loss(per_customer, cost.detach() / customer_count)

    def eval(self, features, c, customer_count):
        prediction, loss = self._prediction_and_loss(features, c, customer_count)
        if self.epoch < self.warmup_epochs:
            prediction, _ = self.warmup.eval(None, c)
        return prediction.detach(), loss

    def loss(self, features, cost, customer_count):
        return self._prediction_and_loss(features, cost, customer_count)[1]

    def get_learnable_parameters(self):
        return list(self.predictor.parameters())

    def epoch_callback(self, model, epoch):
        self.epoch = epoch + 1

    def state_dict(self):
        return {'predictor': self.predictor.state_dict(), 'warmup': self.warmup.state_dict()}

    def load_state_dict(self, state_dict):
        self.predictor.load_state_dict(state_dict['predictor'])
        self.warmup.load_state_dict(state_dict['warmup'])
        if self.warmup.v is not None:
            self.warmup.v = self.warmup.v.to(self.device)


class CriticBaseline(Baseline):

    def __init__(self, critic):
        super(Baseline, self).__init__()

        self.critic = critic

    def eval(self, x, graph, c):
        v = self.critic(x, graph)
        # Detach v since actor should not backprop through baseline, only for loss
        return v.detach(), F.mse_loss(v, c.detach())

    def get_learnable_parameters(self):
        return list(self.critic.parameters())

    def epoch_callback(self, model, epoch):
        pass

    def state_dict(self):
        return {
            'critic': self.critic.state_dict()
        }

    def load_state_dict(self, state_dict):
        critic_state_dict = state_dict.get('critic', {})
        if not isinstance(critic_state_dict, dict):  # backwards compatibility
            critic_state_dict = critic_state_dict.state_dict()
        self.critic.load_state_dict({**self.critic.state_dict(), **critic_state_dict})


class CurrentActorBaseline(Baseline):
    """Greedy cost on each collection instance, using the live PPO behavior weights."""

    def __init__(self, actor, mode):
        self.actor = actor
        self.mode = mode

    @torch.no_grad()
    def eval(self, inputs, cost):
        # PPO has just sampled this batch and has yet to update its actor.
        actor = get_inner_model(self.actor)
        decode_type, training = actor.decode_type, self.actor.training
        mode = getattr(actor, 'mode', 'masked')
        try:
            self.actor.eval()
            actor.set_decode_type('greedy')
            greedy_cost, _, _ = self.actor(inputs, mode=self.mode)
            return greedy_cost, 0
        finally:
            actor.set_decode_type(decode_type)
            actor.mode = mode
            self.actor.train(training)


class DecisionCostBaseline(Baseline):
    """Predict the undiscounted remaining objective from detached actor features."""

    def __init__(self, embedding_dim, device):
        # Give the actor the same sampling RNG stream as the route-credit arm.
        with torch.random.fork_rng(devices=[]):
            self.value = torch.nn.Sequential(
                torch.nn.Linear(2 * embedding_dim + 4, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1),
            ).to(device)

    def predict(self, features):
        return self.value(features).squeeze(-1)

    def loss(self, features, cost_to_go, active):
        return F.mse_loss(self.predict(features)[active] / 10, cost_to_go[active] / 10)

    def get_learnable_parameters(self):
        return list(self.value.parameters())

    def state_dict(self):
        return self.value.state_dict()

    def load_state_dict(self, state_dict):
        self.value.load_state_dict(state_dict)


class RolloutBaseline(Baseline):

    def __init__(self, model, problem, opts, epoch=0):
        super(Baseline, self).__init__()

        self.problem = problem
        self.opts = opts

        self._update_model(model, epoch)

    def _update_model(self, model, epoch, dataset=None):
        self.model = copy.deepcopy(model)
        
        # Fresh data for baseline updates; retain the saved challenge set on resume.
        self.dataset = dataset if dataset is not None else self.problem.make_dataset(
            batch_size=self.opts.rollout_batch_size, num_samples=self.opts.rollout_size,
            **training_dataset_options(self.opts),
        )

        print("\nEvaluating Rollout baseline model on evaluation dataset")
        if self.opts.rollout_batch_size == 1:
            self.bl_vals, _ = rollout_baseline(self.model, self.dataset, self.opts, mode='recursive')
        else:
            self.bl_vals, _ = rollout_baseline(self.model, self.dataset, self.opts, mode='masked')
        self.bl_vals = self.bl_vals.cpu().numpy()
        self.mean = self.bl_vals.mean()
        self.epoch = epoch

    def wrap_dataset(self, dataset):
        print("\nEvaluating + wrapping Rollout baseline on dataset...")
        # Need to convert baseline to 2D to prevent converting to double, see
        # https://discuss.pytorch.org/t/dataloader-gives-double-instead-of-float/717/3

        if self.opts.rollout_batch_size == 1:
            bl_vals, _ = rollout_baseline(self.model, dataset, self.opts, mode='recursive')
        else:
            bl_vals, _ = rollout_baseline(self.model, dataset, self.opts, mode='masked')

        # DataLoader workers must never index CUDA tensors. Cache rollout
        # values on CPU and move each collated batch back to opts.device in
        # train_batch.
        return BaselineDataset(
            dataset, bl_vals.detach().cpu().view(-1, 1)
        )

    def unwrap_batch(self, batch):
        return batch['data'], batch['baseline'].view(-1)  # Flatten result to undo wrapping as 2D

    def eval(self, input, c):
        # Use volatile mode for efficient inference (single batch so we do not use rollout function)
        with torch.no_grad():
            v, _ = self.model(input)
        # There is no loss
        return v, 0

    def epoch_callback(self, model, epoch):
        """
        Challenges the current baseline with the model and replaces the baseline model if it is improved.
        :param model: The model to challenge the baseline by
        :param epoch: The current epoch
        """
        if not should_run_periodic(
            epoch,
            self.opts.baseline_update_every,
            self.opts.epoch_start,
            self.opts.n_epochs,
        ):
            print("Skipping rollout baseline challenge at epoch {} (update interval: {})".format(
                epoch, self.opts.baseline_update_every
            ))
            return

        print("\nEvaluating candidate model on evaluation dataset")
        if self.opts.rollout_batch_size == 1:
            candidate_vals, _ = rollout_baseline(model, self.dataset, self.opts, mode='recursive')
        else:
            candidate_vals, _ = rollout_baseline(model, self.dataset, self.opts, mode='masked')
        candidate_vals = candidate_vals.cpu().numpy()

        candidate_mean = candidate_vals.mean()

        print("Epoch {} candidate mean {}, baseline epoch {} mean {}, difference {}".format(
            epoch, candidate_mean, self.epoch, self.mean, candidate_mean - self.mean))
        if candidate_mean - self.mean < 0:
            # Calc p value
            t, p = ttest_rel(candidate_vals, self.bl_vals)

            p_val = p / 2  # one-sided
            assert t < 0, "T-statistic should be negative"
            print("p-value: {}".format(p_val))
            if p_val < self.opts.bl_alpha:
                print('Update baseline')
                self._update_model(model, epoch)

    def state_dict(self):
        return {
            'model': self.model,
            'dataset': self.dataset,
            'epoch': self.epoch
        }

    def load_state_dict(self, state_dict):
        # We make it such that it works whether model was saved as data parallel or not
        load_model = copy.deepcopy(self.model)
        get_inner_model(load_model).load_state_dict(get_inner_model(state_dict['model']).state_dict())
        self._update_model(load_model, state_dict['epoch'], state_dict['dataset'])


class BaselineDataset(Dataset):

    def __init__(self, dataset=None, baseline=None):
        super(BaselineDataset, self).__init__()

        self.dataset = dataset
        self.baseline = (
            baseline.detach().cpu()
            if torch.is_tensor(baseline)
            else baseline
        )
        assert (len(self.dataset) == len(self.baseline))

    def __getitem__(self, item):
        return {
            'data': self.dataset[item],
            'baseline': self.baseline[item]
        }

    def __len__(self):
        return len(self.dataset)
