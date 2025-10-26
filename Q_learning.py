import gymnasium as gym
import random
import numpy as np
import time
from collections import deque
import pickle
from collections import defaultdict

EPISODES = 50000  # Increased from 30000
LEARNING_RATE = 0.1
DISCOUNT_FACTOR = 0.99
EPSILON = 1.0
EPSILON_DECAY = 0.9995  # Slower decay
EPSILON_MIN = 0.01  # Minimum epsilon value


def default_Q_value():
    return 0

if __name__ == "__main__":
    env_name = "CliffWalking-v1"  # Updated to v1
    env = gym.envs.make(env_name)
    env.reset(seed=1)

    # You will need to update the Q_table in your iteration
    Q_table = defaultdict(default_Q_value) # starts with a pessimistic estimate of zero reward for each state.
    episode_reward_record = deque(maxlen=100)

    for i in range(EPISODES):
        eReward = 0
        finsih = False
        obs = env.reset()[0]

        ##########################################################
        # YOU DO NOT NEED TO CHANGE ANYTHING ABOVE THIS LINE
        # TODO: Replace the following with Q-Learning

        while (not finsih):
            
            if random.uniform(0, 1) < EPSILON:  #selction
                act = env.action_space.sample()  # random action
            else:
                predict = np.array([Q_table[(obs, i)] for i in range(env.action_space.n)])
                act = np.argmax(predict)  #perform action
            

            # action and observe state and reward
            next_obs, reward, terminate, truncate, information = env.step(act)
            eReward += reward  # update episode reward
            finsih = terminate or truncate
            
            #update rule
            if finsih:
                Q_table[(obs, act)] = ((1 - LEARNING_RATE) * Q_table[(obs, act)]) + (LEARNING_RATE * reward)

            else:
                nextPredict = np.array([Q_table[(next_obs, i)] for i in range(env.action_space.n)])
                nextAction = np.argmax(nextPredict)

                Q_table[(obs, act)] = ((1 - LEARNING_RATE) * Q_table[(obs, act)]) + \
                                        (LEARNING_RATE * (reward + (DISCOUNT_FACTOR * Q_table[(next_obs, nextAction)])))
                
                obs = next_obs
        
        #decay
        EPSILON *= EPSILON_DECAY
            
        # END of TODO
        # YOU DO NOT NEED TO CHANGE ANYTHING BELOW THIS LINE
        ##########################################################

        # record the reward for this episode
        episode_reward_record.append(eReward) 
     
        if i % 100 == 0 and i > 0:
            print("LAST 100 EPISODE AVERAGE REWARD: " + str(sum(list(episode_reward_record))/100))
            print("EPSILON: " + str(EPSILON) )
            
        # END of TODO
        # YOU DO NOT NEED TO CHANGE ANYTHING BELOW THIS LINE
        ##########################################################

        # record the reward for this episode
        episode_reward_record.append(eReward) 
     
        if i % 100 == 0 and i > 0:
            print("LAST 100 EPISODE AVERAGE REWARD: " + str(sum(list(episode_reward_record))/100))
            print("EPSILON: " + str(EPSILON) )
    
    
    #### DO NOT MODIFY ######
    model_file = open(f'Q_TABLE_QLearning.pkl' ,'wb')
    pickle.dump([Q_table,EPSILON],model_file)
    model_file.close()
    #########################