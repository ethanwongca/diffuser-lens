'''
Failure labels for the plans in a collect_activations.py folder (plans.tar):
    - plan-level: does any waypoint overlap a wall, and how far apart are waypoints
    - rollout-level: follow the plan in Maze2D from its own start towards its own goal
      with diffuser's plan_maze2d.py controller, and record whether and when it arrives

Tags, as in collect_activations.py:
    [DIFFUSER]  copied from github.com/jannerm/diffuser (maze2d branch) @ 13b4d40
    [D4RL]      geometry read from d4rl pointmaze/maze_model.py @ f2a05c0
    [ADAPTED]   copied from one of the above, then changed (the change is stated)
    [NEW]       written for this project

Run from the diffuser repo root:
    cd diffuser && python ../src/scripts/label_failures.py --plans_dir <collection folder>
'''
import os
import argparse

import numpy as np
import h5py
import webdataset as wds
from tqdm import tqdm

import diffuser.datasets as datasets
from d4rl.pointmaze.maze_model import parse_maze, WALL, U_MAZE, MEDIUM_MAZE, LARGE_MAZE

# [D4RL] maze_model.py: point_maze puts wall (w, h) at world (w + 1, h + 1) with half-size
# 0.5 and the particle body at (1.2, 1.2) on slide joints, so observations (joint
# positions) see a wall centred at (w - 0.2, h - 0.2); the particle is a sphere of size 0.1
WALL_OFFSET = -0.2
WALL_HALF_SIZE = 0.5
BALL_RADIUS = 0.1
MAZES = {'maze2d-umaze-v1': U_MAZE, 'maze2d-medium-v1': MEDIUM_MAZE, 'maze2d-large-v1': LARGE_MAZE}


# [NEW] wall centres in observation coordinates, [n_walls, 2]
def wall_centres(maze_str, offset=WALL_OFFSET):
    return np.argwhere(parse_maze(maze_str) == WALL).astype(np.float64) + offset


# [NEW] how far the ball overlaps the nearest wall at each point (> 0 means overlap)
#   xy : [..., 2] -> [...]
def wall_overlap(xy, centres, radius=BALL_RADIUS):
    ## distance from the ball centre to each wall box (0 if inside the box)
    outside = np.maximum(np.abs(xy[..., None, :] - centres) - WALL_HALF_SIZE, 0)
    return (radius - np.linalg.norm(outside, axis=-1)).max(axis=-1)


# [ADAPTED] diffuser scripts/plan_maze2d.py: main loop
# changed: the episode starts from the plan's own start state and goal (set directly
# instead of reset/set_target), the plan is given instead of sampled, and per-step
# printing/rendering is removed; returns whether and when the goal was reached
def rollout(env, sequence, start, goal):
    env.reset()
    env.set_state(start[:2], start[2:])
    env.set_target(goal[:2])

    total_reward, first_reward_step = 0, -1
    for t in range(env.max_episode_steps):

        state = env.state_vector().copy()

        if t < len(sequence) - 1:
            next_waypoint = sequence[t+1]
        else:
            next_waypoint = sequence[-1].copy()
            next_waypoint[2:] = 0

        ## can use actions or define a simple controller based on state predictions
        action = next_waypoint[:2] - state[:2] + (next_waypoint[2:] - state[2:])

        next_observation, reward, terminal, _ = env.step(action)
        total_reward += reward
        if reward > 0 and first_reward_step < 0:
            first_reward_step = t

        if terminal:
            break

    return {
        'success': total_reward > 0,
        'steps_to_goal': first_reward_step,
        'score': env.get_normalized_score(total_reward),
        'final_goal_distance': float(np.linalg.norm(next_observation[:2] - goal[:2])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plans_dir', required=True)
    parser.add_argument('--dataset', default='maze2d-umaze-v1')
    parser.add_argument('--d4rl_hdf5', default='', help="'' = $D4RL_DATASET_DIR/<maze>-sparse-v1.hdf5")
    parser.add_argument('--no_rollouts', action='store_true')
    args = parser.parse_args()

    centres = wall_centres(MAZES[args.dataset])
    # [NEW] d4rl names the file after the maze, e.g. maze2d-large-v1 -> maze2d-large-sparse-v1.hdf5
    if not args.d4rl_hdf5:
        args.d4rl_hdf5 = os.path.join(os.environ.get('D4RL_DATASET_DIR', os.path.expanduser('~/.d4rl/datasets')),
                                      args.dataset.replace('-v1', '-sparse-v1.hdf5'))

    # [NEW] check the wall geometry: real trajectories can't enter walls, so the right
    # offset gives (almost) no overlap on the D4RL dataset and a wrong one gives some
    with h5py.File(args.d4rl_hdf5, 'r') as f:
        real_xy = f['observations'][:, :2]
    for offset in [WALL_OFFSET, 0.0]:
        overlap = wall_overlap(real_xy, wall_centres(MAZES[args.dataset], offset))
        print(f'[ label_failures ] D4RL data, wall offset {offset:+.1f}: '
              f'{(overlap > 0).mean():.4%} of {len(real_xy)} states overlap a wall, max overlap {overlap.max():.3f}')

    # [NEW] plans written by collect_activations.py, in collection order
    plans = list(wds.WebDataset(os.path.join(args.plans_dir, 'plans.tar')).decode())
    plans.sort(key=lambda s: int(s['__key__'].split('_')[-1]))
    observations = np.concatenate([s['observations.npy'] for s in plans])
    starts = np.concatenate([s['starts.npy'] for s in plans])
    goals = np.concatenate([s['goals.npy'] for s in plans])
    seeds = np.concatenate([[int(s['__key__'].split('_')[-1])] * len(s['starts.npy']) for s in plans])
    print(f'[ label_failures ] {len(observations)} plans from {len(plans)} batches')

    labels = {
        'seed': seeds,
        'index_in_batch': np.concatenate([np.arange(len(s['starts.npy'])) for s in plans]),
        'max_wall_overlap': wall_overlap(observations[..., :2], centres).max(axis=-1),
        'max_waypoint_step': np.linalg.norm(np.diff(observations[..., :2], axis=1), axis=-1).max(axis=-1),
    }
    for tol in [0.0, 0.02, 0.05]:
        print(f'[ label_failures ] plans overlapping a wall by > {tol}: {(labels["max_wall_overlap"] > tol).mean():.2%}')
    print('[ label_failures ] max waypoint step, percentiles 50/90/99/max: '
          + ' / '.join(f'{v:.3f}' for v in np.percentile(labels['max_waypoint_step'], [50, 90, 99, 100])))

    if not args.no_rollouts:
        env = datasets.load_environment(args.dataset)
        results = [rollout(env, observations[i], starts[i], goals[i]) for i in tqdm(range(len(observations)), desc='rollouts')]
        for key in results[0]:
            labels[key] = np.array([r[key] for r in results])
        print(f'[ label_failures ] rollout success rate: {labels["success"].mean():.2%}')
        steps = labels['steps_to_goal'][labels['success']]
        print('[ label_failures ] steps to goal (successes), percentiles 50/90/99/max: '
              + ' / '.join(f'{v:.0f}' for v in np.percentile(steps, [50, 90, 99, 100])))
        collided = labels['max_wall_overlap'] > 0.02
        if collided.any():
            print(f'[ label_failures ] success rate | plan overlaps wall: {labels["success"][collided].mean():.2%} '
                  f'| plan clear: {labels["success"][~collided].mean():.2%}')

    out = os.path.join(args.plans_dir, 'failure_labels.npz')
    np.savez(out, **labels)
    print(f'[ label_failures ] Saved {out}')


if __name__ == '__main__':
    main()
