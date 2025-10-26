# Reinforcement Learning - CliffWalking Environment

This project implements Q-learning and SARSA algorithms for the CliffWalking environment from Gymnasium (formerly OpenAI Gym).

## Project Structure
- `Q_learning.py` - Implementation of Q-learning algorithm
- `SARSA.py` - Implementation of SARSA algorithm
- `Q_TABLE_QLearning.pkl` - Saved Q-table and epsilon value for Q-learning (generated after running)

## Environment
The CliffWalking environment is a grid-world problem where an agent must navigate from the start to the goal while avoiding falling off the cliff. The agent can move in four directions: up, down, left, and right.

## Requirements
- Python 3.x
- gymnasium
- numpy

## Installation
1. Create a virtual environment (recommended)
2. Install required packages:
   ```bash
   pip install gymnasium numpy
   ```

## Implementation Details
### Q-Learning Parameters
- Episodes: 50,000
- Learning Rate: 0.1
- Discount Factor: 0.99
- Initial Epsilon: 1.0
- Epsilon Decay: 0.9995
- Minimum Epsilon: 0.01

### Features
- Uses epsilon-greedy policy for exploration vs exploitation
- Implements Q-table using defaultdict for automatic initialization
- Records average rewards over last 100 episodes
- Saves trained model to pickle file

## Running the Code
To run the Q-learning implementation:
```bash
python Q_learning.py
```

The program will print the average reward for the last 100 episodes every 100 episodes, along with the current epsilon value.

## Output
- Console output shows training progress with average rewards
- Final Q-table and epsilon value are saved to `Q_TABLE_QLearning.pkl`