from glob import glob
from setuptools import setup


name = 'training_localization'
setup(
    name=name,
    version='0.1.0',
    packages=[name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + name]),
        ('share/' + name, ['package.xml', 'README.md']),
        ('share/' + name + '/launch', glob('launch/*.launch.py')),
        ('share/' + name + '/config', glob('config/*')),
    ],
    maintainer='Training maintainers',
    maintainer_email='training@example.org',
    description='Training LiDAR projection and guarded map localization',
    license='Apache-2.0',
    install_requires=['setuptools'],
    entry_points={'console_scripts': [
        'lidar_localization = training_localization.node:main',
        'compare_trajectories = training_localization.compare:main',
    ]},
)
