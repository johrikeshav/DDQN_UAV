import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import matplotlib.pyplot as plt
import random

# USE CTRLAVIARY (Respects Spawn Position)
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics

# --- CONSTANTS ---
MAX_RPM = 21700
H = 0.70  # Hover Power
L = 0.01 # Steering

# ACTION SPACE (Numpy Arrays are CRITICAL here)
ACTION_SPACE = [
    np.array([H, H, H, H]),             # 0: Hover
    np.array([H+0.05, H+0.05, H+0.05, H+0.05]), # 1: Up
    np.array([H-0.05, H-0.05, H-0.05, H-0.05]), # 2: Down
    np.array([H-L, H-L, H+L, H+L]),     # 3: Pitch Forward
    np.array([H+L, H+L, H-L, H-L]),     # 4: Pitch Backward
    np.array([H+L, H-L, H-L, H+L]),     # 5: Roll Right
    np.array([H-L, H+L, H+L, H-L]),     # 6: Roll Left
    np.array([H+L, H-L, H+L, H-L]),     # 7: Yaw
]

N_ACTIONS = len(ACTION_SPACE)
M_SIZE = 10000
LEARNING_RATE = 1e-4
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 0.995
GAMMA = 0.999
BATCH_SIZE = 128
NUM_EPISODES = 1000
MAX_STEPS = 500

class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(QNetwork, self).__init__()
        self.layer1 = nn.Linear(state_dim, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, action_dim)
    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        return self.layer3(x)
    
class DDQNAgent:
    def __init__(self, state_dim, action_dim):
        self.q_o = QNetwork(state_dim, action_dim)
        self.q_t = QNetwork(state_dim, action_dim)
        self.q_t.load_state_dict(self.q_o.state_dict())
        self.memory = deque(maxlen=M_SIZE)
        self.optimizer = optim.Adam(self.q_o.parameters(), lr=LEARNING_RATE)
        self.epsilon = EPS_START

    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, N_ACTIONS - 1)
        with torch.no_grad():
            state = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.q_o(state)
            return q_values.argmax().item()

    def store_transition(self, s, a, r, s_, d):
        self.memory.append((s, a, r, s_, d))

    def update_epsilon(self):
        self.epsilon = max(EPS_END, self.epsilon * EPS_DECAY)

    def update_target(self):
        self.q_t.load_state_dict(self.q_o.state_dict())

    def learn(self):
        if len(self.memory) < BATCH_SIZE:
            return
        batch = random.sample(self.memory, BATCH_SIZE)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards).unsqueeze(1)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones).unsqueeze(1)

        current_q = self.q_o(states).gather(1, actions)
        with torch.no_grad():
            next_actions = self.q_o(next_states).argmax(dim=1, keepdim=True)
            next_q = self.q_t(next_states).gather(1, next_actions)
            target_q = rewards + (GAMMA * next_q * (1 - dones))

        loss = nn.MSELoss()(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

def compute_reward(x, y, z, roll, pitch):
    
    # drone has crashed
    if z < 0.05 or abs(roll) > (np.pi / 2.0) or abs(pitch) > (np.pi / 2.0):
        return -100  

    # as long as the drone is surviving, the reward has three components to it : 
    # distance from target
    # orientation
    # altitude maintainence
    # baseline reward    
    
    position = np.array([x, y, z])
    target = np.array([5.0,5.0,1.0])

    dist = np.linalg.norm(position - target)
    distance_reward = np.exp(-2.0 * dist)

    tilt = abs(roll) + abs(pitch)
    orientation_reward = np.exp(-2.0 * tilt)

    survival_reward = 0.1
    reward = distance_reward + orientation_reward + survival_reward
    return reward

def update_plot(axes, fig, lines, rewards_history, steps_history):
    # Unpack axes and lines
    ax1, ax2 = axes
    line1, line2 = lines

    x_data = np.arange(len(rewards_history))

    # Update Reward Plot (Blue)
    line1.set_xdata(x_data)
    line1.set_ydata(rewards_history)
    ax1.relim()
    ax1.autoscale_view()

    # Update Steps Plot (Red)
    line2.set_xdata(x_data)
    line2.set_ydata(steps_history)
    ax2.relim()
    ax2.autoscale_view()

    fig.canvas.draw()
    fig.canvas.flush_events()

def plot_step_distribution(steps_history):
    """
    Plots a histogram showing how often the agent survived for X steps.
    """
    plt.figure(figsize=(10, 6))
    
    # Create the histogram
    # bins=50 gives a good granularity for 0-500 steps
    plt.hist(steps_history, bins=50, color='#d62728', edgecolor='black', alpha=0.7)
    
    plt.title('Frequency Distribution of Survival Time')
    plt.xlabel('Steps Survived (Max 500)')
    plt.ylabel('Count of Episodes')
    
    # Add a vertical line for the max steps to show "Success"
    plt.axvline(x=500, color='green', linestyle='dashed', linewidth=2, label='Max Steps (Success)')
    plt.legend()
    
    plt.grid(axis='y', alpha=0.5)
    plt.show()

def main():

    # spawn the drone at 1 meter height
    initial_xyzs = np.array([[0, 0, 1.0]]) 
    initial_rpys = np.array([[0, 0, 0]]) 
    
    #Use CtrlAviary Environment for simulations
    env = CtrlAviary(drone_model=DroneModel.CF2X,
                    num_drones=1,
                    initial_xyzs=initial_xyzs,
                    initial_rpys=initial_rpys,
                    physics=Physics.PYB,
                    pyb_freq=240,
                    ctrl_freq=48,
                    gui=False,
                    obstacles=False,
                    user_debug_gui=False,
                    record=False)

    # Get state dimension, initialize agent
    obs, info = env.reset()
    state_dim = len(np.array(obs[0]).flatten())
    agent = DDQNAgent(state_dim, N_ACTIONS)
    
    rewards_history = []
    steps_history = []
    
        # --- UPDATED PLOT SETUP ---
    plt.ion()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    
    # Plot 1: Rewards
    line1, = ax1.plot([], [], 'b-', linewidth=1.5)
    ax1.set_ylabel('Total Reward')
    ax1.set_title('Training Progress(inc hover power to 0.70)')
    
    # Plot 2: Steps
    line2, = ax2.plot([], [], 'r-', linewidth=1.5)
    ax2.set_ylabel('Steps Survived')
    ax2.set_xlabel('Episode')
    
    axes = (ax1, ax2)
    lines = (line1, line2)
    plt.show() 

    crashes = 0
    too_low = 0
    tilt_issue = 0

    # TRAINING LOOP 
    for ep in range(NUM_EPISODES):

        obs, info = env.reset()             # Reset environment
        state = np.array(obs[0]).flatten()  # Get initial state
        total_reward = 0                    # Initialize total reward
        done = False                        # Done flag                       
        step_count = 0                      # Step counter
        
        # EPISODE LOOP
        while not done:
            action_idx = agent.select_action(state) # Select action
            
            # Action to RPM
            action_normalized = ACTION_SPACE[action_idx]
            action_rpm = action_normalized * MAX_RPM
            
            # Step
            obs, reward, terminated, truncated, info = env.step(np.array([action_rpm]))
            step_count += 1

            # getting drone position and orientation
            state_vec = obs[0]
            x, y, z = state_vec[0], state_vec[1], state_vec[2]
            roll, pitch = state_vec[7], state_vec[8]
            
            reward = compute_reward(x, y, z, roll, pitch)
            if terminated or truncated or step_count >= MAX_STEPS:
                done = True

            if reward == -100:        
                print(f"CRASH Step {step_count}: Z={z:.2f}, R={roll:.2f}, P={pitch:.2f}")
                if z < 0.05:
                    too_low += 1
                if abs(roll) > (np.pi / 2.0) or abs(pitch) > (np.pi / 2.0):
                    tilt_issue += 1
                crashes += 1
                done = True

            next_state = np.array(obs[0]).flatten()
            agent.store_transition(state, action_idx, reward, next_state, done)
            agent.learn()
            
            state = next_state
            total_reward += reward
            step_count += 1
            
        agent.update_epsilon()
        if ep % 5 == 0:
            agent.update_target()
        
        rewards_history.append(total_reward)     
        steps_history.append(step_count)   
        update_plot(axes, fig, lines, rewards_history, steps_history)
        print(f"Episode {ep+1}, Steps: {step_count}, Reward: {total_reward:.2f}, Eps: {agent.epsilon:.2f}")

    print(f"Number of crashes: {crashes}")
    print(f" - Due to low altitude: {too_low}")
    print(f" - Due to tilt issues: {tilt_issue}")
    print("------------------------------------")
    print(f"Average Steps per Episode: {np.mean(steps_history)}")
    print(f"Median Steps per Episode: {np.median(steps_history)}")

    plot_step_distribution(steps_history)

    env.close()
    plt.ioff() 
    plt.show()
    torch.save(agent.q_o.state_dict(), "ddqn_drone_final.pth")

if __name__ == "__main__":
    main()