# Автор коду - Скицко Руслан Сергійович, гр. 642П, вар. 20
# Лабораторна робота 15 НАВЧАННЯ З ПІДКРІПЛЕННЯМ
#**************************************************

import argparse
import gymnasium as gym  # Gym не підтримує NumPy 2.0, тому Gymnasium
import pygame

def build_arg_parser():
    parser = argparse.ArgumentParser(description='Run an environment')
    parser.add_argument('--input-env', dest='input_env', required=True,
            choices=['cartpole', 'mountaincar', 'pendulum', 'taxi', 'lake'], 
            help='Specify the name of the environment')
    return parser
#------------------------
if __name__=='__main__':
    print('Робота 15.1 "Створення оточення"')
    print('Виконав: ст. гр. 642П Скицко Руслан Сергійович, вар. 20')
    print('*********************************************')
    args = build_arg_parser().parse_args()
    input_env = args.input_env

    name_map = {'cartpole': 'CartPole-v1', 
                'mountaincar': 'MountainCar-v0',
                'pendulum': 'Pendulum-v1',
                'taxi': 'Taxi-v4',  # Taxi-v3 у Gymnasium 1.x застаріла
                'lake': 'FrozenLake-v1'}

    # створити навколишнє середовище 
    env = gym.make(name_map[input_env], render_mode='human')

    # переустановити середовище у початковий стан
    env.reset()
    pygame.display.set_caption('Скицко Руслан Сергійович, 642П, 20 варіант')

    # імітувати середовище 1000 разів
    for _ in range(1000):
        # Відобразити середовище
        env.render()
        # виконати випадкову дію
        env.step(env.action_space.sample())
    env.close()
