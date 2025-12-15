# Zelda RL (Pixel + RAM extraction)

This repository contains a complete framework to train an RL agent using **Stable-Baselines3** and **PyBoy**
to play _The Legend of Zelda: Link’s Awakening_ (Game Boy). This is largely for fun to get to grips with low-level reinforcement learning implementation for an agent or model.

You will need Python3 installed but beyond that you should be able to jump to quickstart.

https://stable-baselines3.readthedocs.io/en/master/index.html

A few general tips:

 - Spacebar will adjust emulator speed from normal to fast-forward.
 - train.py will crash then reset but then should carry on normally after the first reset.
 - If you're training, terminating the process gracefully should save the model.

**Important:** ROM files are not included. Place your legally obtained ROM file at `roms/zelda.gb`.

![zelda.gif](assets/zelda.gif)

## What’s included
- `env/zelda_env.py` — Gymnasium-compatible environment (image + RAM observations).
- `env/ram_extract.py` — RAM extraction helpers.
- `env/reward_functions.py` — Reward shaping utilities.
- `env/macros.py` — Macro-action definitions.
- `env/curriculum.py` — Curriculum controller.
- `train.py` — Training script using Stable-Baselines3 (PPO).
- `evaluate.py` — Run a trained agent for visual inspection.
- `config.yaml` — Example hyperparameters.
- `requirements.txt` — Python dependencies.

## Quick start
1. Create a virtualenv and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Put your legally obtained ROM in `roms/zelda.gb`.


3. Train / watch:
   ```bash
   python train.py
   ```

4. Evaluate / watch (optional):
   ```bash
   python evaluate.py
   ```

## Notes & caveats
- PyBoy can be slow without headless mode. `window="null"` is used in the env.
- You may need to adapt RAM addresses in `env/ram_extract.py` depending on ROM/version.
- This repo is a starting point: reward shaping, curriculum, and hyperparameters likely need tuning.
- Evaluation most likely won't have the desired result, it will take quite a lot of training steps to get it predicting well.

## How to run TensorBoard (quick steps)

 Start training: python train.py (logs go into ./logs/)

In another terminal run:

```
tensorboard --logdir logs/
```

Open the printed URL (usually http://localhost:6006/) in your browser.

## Metrics Explained

### approx_kl (Approximate KL Divergence) 
This estimates the distance between your old policy and your new policy after an update. PPO is designed to keep this divergence small to ensure stable training. High volatility suggests the updates might be too aggressive or unstable.

### clip_fraction 
This metric shows the fraction of data samples where the policy update was "clipped" (limited by the PPO algorithm's clip_range hyperparameter, typically 0.2). A consistently high clip fraction means the algorithm frequently needs to restrict large changes, which, like approx_kl, is a sign that your policy is trying to update too much in one step, suggesting potential instability or an overly high learning rate.

### entropy_loss 
Entropy measures the randomness or uncertainty of your policy's actions. A higher negative value (as yours becomes more negative) indicates the policy is becoming more confident and less exploratory. While a general downward trend is normal during learning, you want to maintain some level of exploration to avoid getting stuck in a local optimum.

### explained_variance
This measures how well your value function (the critic) predicts the future rewards. A value close to 1.0 is ideal and means the critic is doing a good job of estimating the environment's dynamics and potential future returns.

### reward(s) 
This is the most important graph, representing the actual cumulative reward the agent receives over time. An increasing trend, indicates that the agent is successfully learning to perform the task better. The volatility is common and often indicative of an unstable learning process that could be smoothed out with better hyperparameters.

### value_loss 
This is the error of the value function's predictions. The goal is to minimize this loss, but it often increases initially as rewards increase, before potentially decreasing once rewards stabilize.

# Internal Map

Your internal map should look close to this after about 500k-1M steps of training:

<img src="img.png" alt="zelda" width="290" height="444" />

# 🗡️ Link's Awakening - RL Training Environment

A Gymnasium-compatible environment for training reinforcement learning agents to play *The Legend of Zelda: Link's Awakening* using PyBoy, macro-actions, RAM features, reward shaping, and curriculum learning.

🗂️ env/ram_extract.py — RAM Extraction Helper
What it does

    Reads specific memory addresses in Link’s Awakening from PyBoy.

    Converts that raw memory into a clean, meaningful state vector (health, position, sword flag, room, etc.).

Why it matters

    The game is way too complex to learn from pixels alone.

    Giving the agent key game-state features makes learning 10× faster and prevents “blind” behavior.

    Ram extraction is safe and legal: it's metadata, not copyrighted content.

🏗️ env/macros.py — Macro Action Definitions
What it does

    Defines a higher-level action set (e.g., “walk up for 6 frames”).

    Maps each macro-action to how many frames it should be applied.

Why it matters

    Game Boy requires holding buttons for movement; single-frame actions fail.

    Without macros, the agent gets stuck or wiggles uselessly.

    Macro-actions give the agent “motor control” like a human.

🎯 env/reward_functions.py — Reward Shaping System
What it does

    Computes reward based on game progress:

        entering new rooms

        losing or gaining health

        obtaining sword

        collecting keys

        basic exploration encouragement

Why it matters

    Zelda has extremely sparse rewards if you rely only on end goals.

    Reward shaping gives the agent midway signals that guide learning.

    The rewards here are largely hoping for the best

    it's very unlikely to obtain the sword or enter the dungeon.

🎓 env/curriculum.py — Curriculum Learning Controller
What it does

    Tracks the current “stage” of learning:

        Find the sword

        Find new rooms


🎮 env/zelda_env.py — Full Gym Environment
What it does

This is the core of the project.

    Wraps PyBoy in a Gymnasium-compatible environment.

    Provides:

        Observation:

            84×84 grayscale Game Boy screen

            8-dim RAM feature vector

        Action space: macro-actions

        Step logic

        Reset logic

        Reward calculation and curriculum scaling

    Handles linking all the subcomponents into one cohesive environment.

Why it matters

    Stable-Baselines3 requires Gym environments.

    This file defines how RL agents “see” the world and “take actions”.

    Without it, the rest of the system wouldn’t connect.

📚 config.yaml — External Configuration
What it does

    Stores hyperparameters like:

        learning rate

        gamma

        batch size

        number of environments

Why it matters

    Keeps training config separate from code.

    Makes experiments reproducible and easier to manage.

    Recommended for scaling RL projects.

🏋️‍♂️ train.py — Main Training Script
What it does

    Creates multiple parallel Zelda environments for faster training. 
    Set to 1 for demo purposes but can easily scale

    Initializes a PPO agent with:

        CNN for images

        MLP for RAM vector

    Starts RL training (millions of timesteps).

    Saves the trained model.

Why it matters

    This is where learning actually happens.

    Uses Stable-Baselines3’s PPO, which is very effective for simple input learning.

    Parallelization speeds up training.

🎥 evaluate.py — Run the Trained Agent
What it does

    Loads the PPO model saved after training.

    Runs the game in “play mode”.

    Uses the PPO model to predict actions based on observations.

Why it matters

    You need a way to test if training succeeded.

    Helps verify that the rewards and macro-actions are working.

    Lets you watch your AI try to progress.

🧩 How Everything Fits Together

```
+------------------------+           +------------------------+
|       zelda_env        | <-------- |      ram_extract       |
|    (Gym Interface)     |           +------------------------+
|                        |
|   uses macros.py for   |
|        actions          |
|   uses reward_functions |
|   uses curriculum       |
+-----------+------------+
            |
            |
            v
+------------------------+
|       train.py         |
|  (Stable Baselines 3)  |
+------------------------+
            |
            v
   RL Agent learns PPO
            |
            v
+------------------------+
|     evaluate.py        |
+------------------------+
```

