from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'drone_rl'

model_files = []
for root, dirs, files in os.walk('models'):
    for file in files:
        relative_path = os.path.join(root, file)
        install_dir = os.path.join('share', package_name, root)
        model_files.append((install_dir, [relative_path]))

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.sdf')),
    ] + model_files,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='aul',
    maintainer_email='aul@todo.todo',
    description='ROS2 and Gazebo Reinforcement Learning framework for training a drone to fly straight.',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'train = drone_rl.train:main',
            'validate = drone_rl.validate:main',
        ],
    },
)
