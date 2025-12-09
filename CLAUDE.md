# Claude Code Development Guide - Robotic Pick-and-Place RL

This document provides context and implementation guidance for working on this project with Claude Code.

## Project Context

The developer is:
- Learning deep RL (first hands-on project combining RL + DL)
- Running this project in parallel with a Scrabble RL agent
- Looking for experience with continuous control (complementing discrete Scrabble actions)
- Working in fully simulated environments (no real hardware)

This project should be **faster to iterate** than Scrabble, providing quick wins and momentum while Scrabble is training.

## Implementation Philosophy

### Use Existing Tools
Unlike Scrabble where we're building everything from scratch, for robotics we should:
- Start with `panda-gym` (pre-built Gymnasium environments)
- Use Stable-Baselines3 (battle-tested SAC implementation)
- Focus on understanding rather than reimplementation

This gets you to interesting problems faster: reward design, curriculum learning, generalization.

### Iterate Quickly
- Each training run should be 10-30 minutes max initially
- Use shorter episodes (50 steps) for faster feedback
- Log everything, visualize often
- Don't wait for perfect performance; move to next challenge

### Understand Through Experimentation
Once basic training works, run ablations:
- Dense vs sparse rewards
- Different network architectures
- Varying environment difficulty
- This is where the learning happens

## Phase 1 Implementation Plan

### Step 1: Environment Setup & Validation (Day 1)

**Install and Test:**
```bash
pip install gymnasium panda-gym stable-baselines3 tensorboard
```

**Create minimal test script:**
```python
import gymnasium as gym
import panda_gym

# Test environment
env = gym.make('PandaPickAndPlace-v3', render_mode='human')
obs, info = env.reset()
print(f"Observation space: {env.observation_space}")
print(f"Action space: {env.action_space}")

# Run random policy
for i in range(100):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"Step {i}: reward={reward:.3f}, success={info.get('is_success', False)}")
    if terminated or truncated:
        obs, info = env.reset()

env.close()
```

**Validate Understanding:**
- What does the observation dict contain? (achieved_goal, desired_goal, observation)
- What's the action space dimension? (Should be 4: 3D end-effector delta + gripper)
- What does success look like? (Object within tolerance of target)
- What's the baseline success rate? (Random should be ~0%)

### Step 2: Baseline SAC Training (Day 1-2)

Start with Stable-Baselines3's SAC - don't implement from scratch yet.

**Minimal Training Script:**
```python
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
import gymnasium as gym
import panda_gym

# Create environment
env = gym.make('PandaPickAndPlace-v3')
eval_env = gym.make('PandaPickAndPlace-v3')

# Create SAC agent
model = SAC(
    "MultiInputPolicy",  # Handles dict observations
    env,
    learning_rate=3e-4,
    buffer_size=1_000_000,
    batch_size=256,
    gamma=0.99,
    tau=0.005,
    verbose=1,
    tensorboard_log="./logs/"
)

# Evaluation callback
eval_callback = EvalCallback(
    eval_env,
    eval_freq=5000,
    n_eval_episodes=20,
    deterministic=True,
    render=False
)

# Train
model.learn(
    total_timesteps=500_000,  # Start with 500K
    callback=eval_callback
)

model.save("sac_pickplace")
```

**Expected Results:**
- First 50K steps: Random exploration, ~0% success
- 100K-200K: Start seeing some grasps
- 300K-500K: Should reach 30-50% success rate
- If not improving by 200K, something is wrong

**What to Log:**
```python
# Add custom callback for detailed logging
class DetailedLoggingCallback(BaseCallback):
    def _on_step(self):
        if self.locals.get('infos'):
            for info in self.locals['infos']:
                if 'is_success' in info:
                    self.logger.record('success', info['is_success'])
                # Log any other useful info
        return True
```

### Step 3: Understanding the Observation Space (Day 2)

panda-gym uses a dictionary observation with three keys:
```python
{
    'observation': [robot joint positions, gripper state, object pose, ...],
    'achieved_goal': [current object position],
    'desired_goal': [target position]
}
```

This is designed for **Hindsight Experience Replay (HER)**, which re-labels failed trajectories.

**With HER (Recommended):**
```python
from stable_baselines3 import HerReplayBuffer, SAC

model = SAC(
    "MultiInputPolicy",
    env,
    replay_buffer_class=HerReplayBuffer,
    replay_buffer_kwargs={
        'n_sampled_goal': 4,
        'goal_selection_strategy': 'future',
    },
    learning_rate=3e-4,
    buffer_size=1_000_000,
    ...
)
```

**Why HER Helps:**
- Agent learns from failures by asking "what if that WAS the goal?"
- Critical for sparse rewards
- Can reduce training time by 2-3x

### Step 4: Reward Engineering (Day 3-4)

The default panda-gym reward is sparse: 0 or -1 (success or not).

**Experiment with dense rewards:**
```python
# Wrap environment to add dense rewards
class DenseRewardWrapper(gym.Wrapper):
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Extract positions
        object_pos = obs['achieved_goal']
        target_pos = obs['desired_goal']
        gripper_pos = obs['observation'][:3]  # First 3 elements
        
        # Dense reward components
        dist_to_object = np.linalg.norm(gripper_pos - object_pos)
        dist_to_target = np.linalg.norm(object_pos - target_pos)
        
        dense_reward = 0.0
        dense_reward -= dist_to_object * 0.1  # Reaching
        dense_reward -= dist_to_target * 0.5  # Placing
        
        # Check if grasped (height above table)
        if object_pos[2] > 0.42:  # Table height ~0.4
            dense_reward += 1.0  # Bonus for lifting
        
        # Keep sparse success bonus
        if info['is_success']:
            dense_reward += 10.0
        
        return obs, dense_reward, terminated, truncated, info
```

**Experiment Plan:**
1. Train with sparse reward (baseline)
2. Train with dense reward
3. Train with dense + HER
4. Compare: success rate, sample efficiency, final performance

### Step 5: Curriculum Learning (Day 4-5)

Make the task progressively harder.

**Curriculum Ideas:**
```python
# Stage 1: Fixed object and target positions
# Stage 2: Random target, fixed object
# Stage 3: Random object, fixed target  
# Stage 4: Both random
# Stage 5: Larger workspace
# Stage 6: Different object shapes

class CurriculumWrapper(gym.Wrapper):
    def __init__(self, env, stage=1):
        super().__init__(env)
        self.stage = stage
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        
        if self.stage == 1:
            # Override with fixed positions
            self.env.unwrapped.goal = np.array([0.3, 0.0, 0.45])
            self.env.unwrapped.object_position = np.array([0.35, 0.1, 0.42])
        # ... implement other stages
        
        return obs, info
```

**Progressive Training:**
1. Train on stage 1 until 90% success
2. Load weights, train on stage 2
3. Continue through stages
4. Compare with training directly on stage 4

### Step 6: Visualization & Debugging (Ongoing)

**Watch Trained Agent:**
```python
env = gym.make('PandaPickAndPlace-v3', render_mode='human')
model = SAC.load("sac_pickplace")

obs, info = env.reset()
for _ in range(500):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        print(f"Success: {info['is_success']}")
        obs, info = env.reset()
```

**Record Videos:**
```python
from stable_baselines3.common.vec_env import VecVideoRecorder, DummyVecEnv

env = DummyVecEnv([lambda: gym.make('PandaPickAndPlace-v3', render_mode='rgb_array')])
env = VecVideoRecorder(env, "videos/", record_video_trigger=lambda x: x % 1000 == 0)

# Training automatically records videos every 1000 steps
```

**TensorBoard Monitoring:**
```bash
tensorboard --logdir ./logs/
```

Watch for:
- Success rate over time (should increase)
- Episode length (should decrease as agent gets better)
- Actor/critic losses (should be stable, not NaN)
- Entropy (should decrease but not collapse to zero)

## Common Issues & Solutions

### Issue: Agent Not Learning (Success Rate Stuck at 0%)

**Diagnose:**
1. Is agent reaching the object? → Log gripper-object distance
2. Is agent grasping? → Log gripper state when near object  
3. Is reward signal present? → Log mean episode reward

**Solutions:**
- Add dense rewards for reaching
- Increase exploration (learning_starts=10000)
- Check action scaling (actions should be small deltas)
- Simplify task (fixed positions, larger objects)

### Issue: Training is Unstable (Loss Spikes, NaN Values)

**Solutions:**
- Reduce learning rate: 3e-4 → 1e-4
- Gradient clipping: `max_grad_norm=0.5` in SAC
- Check observation normalization (SB3 should handle this)
- Increase batch size: 256 → 512

### Issue: Success Rate Plateaus (e.g., stuck at 40%)

**Diagnose:**
- Where is it failing? (reaching, grasping, placing?)
- Is it consistent or random? (bad luck or bad policy?)

**Solutions:**
- More training (some tasks need 1M+ steps)
- Better reward shaping for the failure mode
- Increase network capacity: `net_arch=[256, 256]` → `[512, 512]`
- Use HER if not already

### Issue: Sim is Too Slow

**Solutions:**
- Disable rendering during training: `render_mode=None`
- Reduce control frequency if customizing environment
- Use vectorized environments: `SubprocVecEnv` for parallel envs
- Get faster hardware (GPU helps with neural net, not sim)

## Advanced Topics (Phase 2+)

### Custom Environment Modifications

If you want to modify the task:
```python
# Inherit from panda-gym environment
from panda_gym.envs.robots import Panda
from panda_gym.envs.tasks import PickAndPlace

class CustomPickAndPlace(PickAndPlace):
    def __init__(self):
        super().__init__()
        # Modify task parameters
        self.distance_threshold = 0.02  # Tighter tolerance
    
    def compute_reward(self, achieved_goal, desired_goal, info):
        # Custom reward function
        distance = np.linalg.norm(achieved_goal - desired_goal)
        return -distance  # Dense distance reward
```

### Visual Observations

For vision-based manipulation:
```python
# Use image observations instead of state
env = gym.make('PandaPickAndPlace-v3', render_mode='rgb_array')

# Wrap to extract camera images
class VisionWrapper(gym.ObservationWrapper):
    def observation(self, obs):
        # Get camera image
        image = self.env.render()
        return {
            'image': image,
            'state': obs['observation'],  # Keep proprioception
            'achieved_goal': obs['achieved_goal'],
            'desired_goal': obs['desired_goal'],
        }

# Use CNN policy
model = SAC("MultiInputPolicy", env, policy_kwargs={
    'features_extractor_class': CustomCNN,
    'features_extractor_kwargs': {'features_dim': 256}
})
```

### Domain Randomization

For better generalization and sim-to-real:
```python
class RandomizedWrapper(gym.Wrapper):
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        
        # Randomize physics
        self.env.unwrapped.set_base_pose(
            'object',
            np.random.uniform([0.3, -0.2, 0.4], [0.4, 0.2, 0.45])
        )
        
        # Randomize object properties
        object_id = self.env.unwrapped.object_id
        mass = np.random.uniform(0.05, 0.5)
        p.changeDynamics(object_id, -1, mass=mass)
        
        return obs, info
```

## Comparison with Scrabble Project

These projects teach complementary skills:

| Aspect | Scrabble RL | Pick-and-Place RL |
|--------|-------------|-------------------|
| Action space | Discrete, masked | Continuous, bounded |
| State space | Symbolic (board) | Numeric (poses) |
| Dynamics | Deterministic rules | Stochastic physics |
| Reward | Sparse (win/loss) | Dense (distance) |
| Training time | Long (100K+ episodes) | Medium (500K steps) |
| Debugging | Logic errors | Stability issues |
| Key challenge | Action space size | Exploration |

**Workflow Suggestion:**
- Morning: Debug/design Scrabble environment
- Afternoon: Run Scrabble training (long)
- Evening: Experiment with pick-and-place (quick iterations)
- Next morning: Analyze Scrabble results, continue pick-and-place

## Success Criteria for Phase 1

You've successfully completed Phase 1 when:
- SAC agent achieves 80%+ success rate
- You understand when/why HER helps
- You've experimented with 3+ reward functions
- You can visualize and interpret learned behavior
- Training is reproducible (seeded, logged, saved)

## Resources & References

**Documentation:**
- Stable-Baselines3: https://stable-baselines3.readthedocs.io/
- panda-gym: https://github.com/qgallouedec/panda-gym
- Gymnasium: https://gymnasium.farama.org/

**Papers to Read:**
- SAC: "Soft Actor-Critic: Off-Policy Maximum Entropy RL" (Haarnoja et al., 2018)
- HER: "Hindsight Experience Replay" (Andrychowicz et al., 2017)
- TD3: "Addressing Function Approximation Error" (Fujimoto et al., 2018)

**Debugging Resources:**
- SB3 Common issues: Check their GitHub issues
- RL debugging guide: Andrej Karpathy's blog post

## Development Checklist

Week 1:
- [ ] Environment setup and validation
- [ ] Baseline SAC training (sparse reward)
- [ ] Success rate > 0% by 200K steps
- [ ] Visualization working

Week 2:
- [ ] Dense reward experiments
- [ ] HER integration
- [ ] Success rate > 50%
- [ ] TensorBoard dashboard setup

Week 3:
- [ ] Curriculum learning implementation
- [ ] Success rate > 80%
- [ ] Ablation studies documented
- [ ] Video recordings of best agent

Week 4:
- [ ] Generalization tests (random positions)
- [ ] Different objects/weights
- [ ] Final evaluation metrics
- [ ] Clean code, pushed to GitHub

Good luck! This should be a fun, fast-moving project that complements your Scrabble work nicely.