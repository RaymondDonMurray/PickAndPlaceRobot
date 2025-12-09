# Deep RL Robotic Pick-and-Place

A reinforcement learning agent that learns to perform robotic manipulation tasks, specifically pick-and-place operations using continuous control algorithms.

## Project Overview

This project implements deep RL for robotic manipulation using simulated environments. The agent learns to:
1. Reach and grasp objects
2. Lift them without dropping
3. Move to target locations
4. Place objects precisely

The project uses continuous control algorithms (SAC/TD3) and explores the fundamentals of robot learning including:
- Continuous action spaces
- Multi-modal observations (vision + proprioception)
- Dense vs sparse rewards
- Contact-rich physics

## Why Pick-and-Place?

Pick-and-place is a fundamental robotics task that teaches:
- **Continuous control**: Smooth, precise joint movements
- **Sensor fusion**: Combining camera and joint position data
- **Contact dynamics**: Grasping without crushing or dropping
- **Goal-directed behavior**: Clear success criteria
- **Real-world relevance**: Warehouse automation, assembly, etc.

## Technical Approach

### Environment
- **Simulator**: PyBullet (free, lightweight) or MuJoCo (more realistic)
- **Robot**: Franka Panda arm (7-DOF) or similar
- **Objects**: Simple geometric shapes (cubes, cylinders) initially
- **Workspace**: Tabletop environment with spawn zones

### State Representation
- **Proprioceptive**: Joint positions, velocities, end-effector pose, gripper state
- **Visual**: RGB or depth camera view (optional, for advanced phase)
- **Task**: Object pose, target pose, distance to goal

### Action Space
- **Continuous**: Joint velocities or end-effector delta positions
- **Dimension**: 7-8 DOF (arm joints + gripper)
- **Bounded**: Actions clipped to safe ranges

### Algorithm
**Primary: SAC (Soft Actor-Critic)**
- Off-policy: Sample efficient
- Maximum entropy: Encourages exploration
- Continuous actions: Natural fit for robotics
- Stable: Good for contact-rich tasks

**Alternative: TD3 (Twin Delayed DDPG)**
- Also works well for continuous control
- Simpler than SAC
- Good baseline comparison

### Reward Structure

**Dense Reward (Recommended for Learning):**
```python
reward = 0.0
# Reaching reward
reward += -distance_to_object * 0.1
# Grasping reward  
if grasped:
    reward += 2.0
    # Lifting reward
    reward += (object_height - table_height) * 1.0
    # Placing reward
    reward += -distance_to_target * 0.5
# Success bonus
if placed_successfully:
    reward += 10.0
```

**Sparse Reward (Harder, More Realistic):**
```python
reward = 1.0 if placed_successfully else 0.0
```

### Training Curriculum
1. **Phase 1: Reaching** - Just touch the object
2. **Phase 2: Grasping** - Pick up the object
3. **Phase 3: Lifting** - Lift to a certain height
4. **Phase 4: Moving** - Move while holding
5. **Phase 5: Placing** - Complete pick-and-place

## Implementation Phases

### Phase 1: Basic Pick-and-Place
- Single cube, fixed positions
- Dense rewards for all stages
- Tabletop environment
- Goal: 80%+ success rate

### Phase 2: Generalization
- Random object and target positions
- Multiple object types (cube, cylinder, sphere)
- Varying object properties (size, weight)
- Goal: Robust policy across conditions

### Phase 3: Visual Observations
- Add camera observations
- Learn from RGB or depth images
- Test sim-to-real transferability concepts
- Goal: Vision-based manipulation

### Phase 4: Advanced Tasks
- Stacking multiple objects
- Precise placement (tight tolerances)
- Obstacle avoidance
- Multiple objects in scene

## Evaluation Metrics

- **Success rate**: % of episodes with successful placement
- **Episode length**: Steps to completion
- **Efficiency**: Trajectory smoothness, jerk minimization
- **Robustness**: Performance variance across random seeds
- **Generalization**: Success on unseen object/target positions

## Tech Stack

- **Physics Engine**: PyBullet or MuJoCo
- **RL Framework**: Stable-Baselines3
- **Environment Interface**: Gymnasium (panda-gym or custom)
- **Deep Learning**: PyTorch
- **Visualization**: PyBullet GUI or MuJoCo viewer
- **Compute**: GPU recommended but not required for Phase 1

## Project Structure

```
pickplace-rl/
├── envs/
│   ├── panda_pickplace.py       # Custom Gymnasium env
│   ├── robot_utils.py           # Kinematics, collision checking
│   └── reward_functions.py      # Dense and sparse rewards
├── agents/
│   ├── sac_agent.py             # SAC implementation
│   ├── td3_agent.py             # TD3 implementation  
│   └── network.py               # Actor-Critic networks
├── training/
│   ├── train.py                 # Training loop
│   ├── curriculum.py            # Curriculum learning
│   └── evaluation.py            # Evaluation metrics
├── config/
│   ├── panda_pickplace.yaml     # Environment config
│   ├── sac_config.yaml          # SAC hyperparameters
│   └── td3_config.yaml          # TD3 hyperparameters
├── utils/
│   ├── logging.py               # TensorBoard logging
│   └── visualization.py         # Episode rendering
└── tests/
    └── test_env.py              # Environment tests
```

## Getting Started

```bash
# Install dependencies
pip install -r requirements.txt

# Option 1: Using panda-gym (easiest)
pip install panda-gym
python train_panda_gym.py

# Option 2: Custom environment
python train_custom.py --config config/panda_pickplace.yaml

# Evaluate trained agent
python evaluate.py --checkpoint checkpoints/best_model.zip --episodes 100

# Watch agent (GUI visualization)
python play.py --checkpoint checkpoints/best_model.zip
```

## Quick Start with panda-gym

```python
import gymnasium as gym
import panda_gym

# Create environment
env = gym.make('PandaPickAndPlace-v3', render_mode='human')

# Simple random policy
obs, info = env.reset()
for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()
```

## Challenges & Considerations

### Contact Dynamics
- Grasping is sensitive to gripper force
- Need proper friction coefficients
- Object slip is common failure mode

### Exploration
- High-dimensional continuous action space is hard to explore
- Dense rewards help guide exploration
- Consider: HER (Hindsight Experience Replay) for sparse rewards

### Sample Efficiency
- Robot learning is sample-hungry
- Off-policy algorithms (SAC, TD3) are better than on-policy (PPO)
- Expect 100K-1M environment steps for reliable learning

### Sim-to-Real Gap
- Simulation is never perfect
- Domain randomization helps (vary physics parameters)
- Visual observations increase transfer difficulty

## Hyperparameter Suggestions

### SAC (Starting Point)
```yaml
learning_rate: 3e-4
buffer_size: 1_000_000
batch_size: 256
gamma: 0.99
tau: 0.005  # Target network update rate
train_freq: 1
gradient_steps: 1
learning_starts: 1000
```

### Environment
```yaml
max_episode_steps: 50  # Short episodes for faster iteration
action_repeat: 1       # No frame skip initially
control_frequency: 20  # Hz
```

## Debugging Tips

### Agent Not Learning
- Check reward scaling (too large/small?)
- Verify action bounds match environment
- Ensure exploration is happening (log entropy)
- Try dense rewards if using sparse

### Unstable Behavior
- Reduce learning rate
- Increase batch size
- Check for NaN values in gradients
- Verify normalization of observations

### Low Success Rate
- Simplify task (fewer constraints)
- Increase reward shaping
- Check if agent is reaching at all
- Visualize failed episodes

## Extensions & Future Work

- **Multi-modal sensing**: RGB-D + force/torque sensors
- **Dynamic objects**: Moving targets, rolling objects
- **Bi-manual manipulation**: Two arms coordinating
- **Deformable objects**: Cloth, rope, soft items
- **Sim-to-real transfer**: Deploy on real robot
- **Hierarchical RL**: High-level planner + low-level controller

## Resources

- Stable-Baselines3 docs: https://stable-baselines3.readthedocs.io/
- panda-gym: https://github.com/qgallouedec/panda-gym
- PyBullet quickstart: https://pybullet.org/
- SAC paper: https://arxiv.org/abs/1801.01290
- TD3 paper: https://arxiv.org/abs/1802.09477

## Comparison with Other Projects

This pick-and-place project complements the Scrabble RL project:
- **Continuous vs Discrete**: Different action space handling
- **Dense vs Sparse**: Reward design trade-offs
- **Physics vs Logic**: Contact dynamics vs game rules
- **Real-time vs Turn-based**: Different temporal dynamics

Together, they provide comprehensive deep RL experience!

## License

MIT