# Автор коду - Скицко Руслан Сергійович, гр. 642П, вар. 20
# Лабораторна робота 15 НАВЧАННЯ З ПІДКРІПЛЕННЯМ
#**************************************************

import argparse
import gymnasium as gym  # Gym не підтримує NumPy 2.0, тому Gymnasium
import pygame

def build_arg_parser():
    parser = argparse.ArgumentParser(description='Run an environment')
    parser.add_argument('--input-env', dest='input_env', required=True,
            choices=['cartpole', 'mountaincar', 'pendulum'], 
            help='Specify the name of the environment')
    return parser

if __name__=='__main__':
    print('Робота 15.2 "Створення агента навчання"')
    print('Виконав: ст. гр. 642П Скицко Руслан Сергійович, вар. 20')
    print('*********************************************')
    args = build_arg_parser().parse_args()
    input_env = args.input_env

    name_map = {'cartpole': 'CartPole-v1', 
                'mountaincar': 'MountainCar-v0',
                'pendulum': 'Pendulum-v1'}

    # Create the environment 
    env = gym.make(name_map[input_env], render_mode='human')

    # Start iterating 
    for _ in range(20):
        # Reset the environment
        observation = env.reset()
        pygame.display.set_caption('Скицко Руслан Сергійович, 642П, 20 варіант')

        # Iterate 100 times
        for i in range(100):
            # Render the environment
            env.render()

            # Print the current observation
            print(observation)

            # Take action 
            action = env.action_space.sample()

            # Extract the observation, reward, status and 
            # other info based on the action taken
            observation, reward, done, truncated, info = env.step(action)
            
            # Check if it's done
            if done:
                print('Episode finished after {} timesteps'.format(i+1))
                break
