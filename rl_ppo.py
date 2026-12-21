"""Small causal actor-critics for the local research worker. No broker or file loader."""
import math

import torch
from torch import nn

if __package__:
    from .rl_market import valid_width
else:
    from rl_market import valid_width


WIDTH = 32
GAMMA = .99
GAE_LAMBDA = .95
CLIP = .2
EPOCHS = 4
LR = 3e-4


class ActorCritic(nn.Module):
    """Shared encoder, independent per-symbol/day state, exposure-aware actor and critic.

    The unidirectional market encoder does not depend on the simulated account.
    Evaluate both prior-position branches in parallel, then pick the branch for
    the actual account state at each step. No seed, day, symbol or future bar
    statistics enter the network.
    """

    def __init__(self, inputs, recurrent, width=WIDTH):
        super().__init__()
        if not valid_width(width):
            raise ValueError("정책의 은닉층 크기를 확인하세요.")
        self.width = width
        self.recurrent = recurrent
        self.encoder = nn.Sequential(nn.Linear(inputs, width), nn.Tanh())
        self.memory = nn.LSTM(width, width, batch_first=True) if recurrent else None
        self.head = nn.Sequential(nn.Linear(width+1, width), nn.Tanh(), nn.Linear(width, 3))
        self.register_buffer("positions", torch.tensor([0., 1.]), persistent=False)

    def forward(self, market, state=None):
        """Return [episode, time, prior position, output] and an optional LSTM (h, c)."""
        x = self.encoder(market)
        if self.memory is not None:
            x, state = self.memory(x, state)
        elif state is not None:
            raise ValueError("PPO에는 이전 LSTM 상태를 전달할 수 없습니다.")
        features = x.unsqueeze(2).expand(-1, -1, 2, -1)
        held = self.positions.view(1, 1, 2, 1).expand(*x.shape[:2], 2, 1)
        return self.head(torch.cat([features, held], dim=-1)), state

    @torch.inference_mode()
    def predict(self, features, held, state=None):
        """One decision per independent stream. Reset state to None at each session start."""
        device = self.positions.device
        x = torch.as_tensor(features, dtype=torch.float32, device=device)
        branch = torch.as_tensor(held, dtype=torch.long, device=device)
        if (x.ndim != 2 or not torch.isfinite(x).all() or branch.shape != (len(x),)
                or not ((branch == 0) | (branch == 1)).all()):
            raise ValueError("관측값 또는 보유 상태 오류")
        out, memory = self(x[:, None], state)
        logits = out[torch.arange(len(x), device=device), 0, branch, :2]
        return logits.argmax(-1).tolist(), memory


def advantages(rewards, values):
    """A complete episode is terminal, so no bootstrap across a session boundary."""
    if not rewards or len(values) != len(rewards):
        raise ValueError("학습 경로 길이가 일치하지 않습니다.")
    gae, future = 0., 0.
    result = [0.] * len(values)
    for i in reversed(range(len(values))):
        residual = rewards[i] + GAMMA*future - values[i]
        gae = residual + GAMMA*GAE_LAMBDA*gae
        result[i], future = gae, values[i]
    return result


def _batch(episodes, device):
    return nn.utils.rnn.pad_sequence(
        [torch.as_tensor(e.features, dtype=torch.float32) for e in episodes],
        batch_first=True).to(device)


def rollout(net, episodes, simulate, rng=None):
    """simulate(episode, choose) settles one complete episode in chronological order.

    choose(t, held) returns the target position (0 cash / 1 long). Evaluation
    uses greedy actions, while training samples the current on-policy categorical.
    """
    x = _batch(episodes, net.positions.device)
    with torch.no_grad():
        output, _ = net(x)
        logs = output[..., :2].log_softmax(-1)
        branches = torch.cat((logs, output[..., 2:]), dim=-1).cpu().tolist()
    paths, reports = [], []
    for index, episode in enumerate(episodes):
        actions, values, logp, exposure = [], [], [], []

        def choose(t, held):
            if t != len(actions) or held not in (0, 1):
                raise ValueError("학습 계좌의 행동 순서가 올바르지 않습니다.")
            flat, long, value = branches[index][t][held]
            action = int(long > flat) if rng is None else int(rng.random() < math.exp(long))
            exposure.append(held)
            actions.append(action)
            values.append(value)
            logp.append(long if action else flat)
            return action

        rewards, report = simulate(episode, choose)
        if len(rewards) != len(episode.features) or len(actions) != len(rewards):
            raise ValueError("관측과 행동 수가 일치하지 않습니다.")
        reports.append(report)
        if rng is not None:
            advantage = advantages(rewards, values)
            paths.extend((index,t,held,action,old,adv,adv+value) for t,(held,action,old,adv,value)
                         in enumerate(zip(exposure, actions, logp, advantage, values)))
    return reports, x, paths


def update(net, optimizer, x, paths):
    """Full on-policy batch with truncated episodes excluded and padding masked.

    Recompute each contiguous LSTM trajectory from its zero state every epoch.
    Gradients never bridge a different session. Old log probabilities and GAE
    targets are detached constants throughout all clipped PPO updates.
    """
    if len(paths) < 2:
        raise ValueError("PPO 학습에는 두 개 이상의 전이가 필요합니다.")
    data = torch.tensor(paths, device=x.device, dtype=torch.float32)
    b, t, held, action = data[:, :4].long().unbind(1)
    old, advantage, target = data[:, 4:].unbind(1)
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    total = []
    for _ in range(EPOCHS):
        out, _ = net(x)
        selected = out[b, t, held]
        logits, value = selected[:, :2], selected[:, 2]
        logp = logits.log_softmax(-1)
        ratio = (logp.gather(1, action[:, None]).squeeze(1) - old).exp()
        policy = -torch.minimum(ratio*advantage, ratio.clamp(1-CLIP, 1+CLIP)*advantage).mean()
        cost = (value - target).square().mean()
        entropy = -(logp.exp()*logp).sum(dim=1).mean()
        loss = policy + .5*cost - .01*entropy
        if not torch.isfinite(loss):
            raise ValueError("학습 손실이 유한하지 않습니다.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), .5, error_if_nonfinite=True)
        optimizer.step()
        total.append(float(loss.detach()))
    return sum(total)/len(total)
