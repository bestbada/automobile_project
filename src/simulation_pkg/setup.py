import os
from glob import glob
from setuptools import setup

package_name = 'simulation_pkg'
sub_package_name = 'simulation_pkg/lib'

setup(
    name=package_name,
    version='0.0.0',
    
    packages=[package_name, sub_package_name],
    
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name,'launch'), glob('launch/*')),
        (os.path.join('share', package_name,'worlds'), glob('worlds/*')),
        # 차·트랙·바닥 모델을 폴더째 설치(안 하면 다른 PC에서 매트가 안 보인다)
        *[(os.path.join('share', package_name, d), [os.path.join(d, f) for f in fs])
          for m in ('cle53', 'race_track_real', 'lobby_floor', 'lobby_window')
          for d, _, fs in os.walk(os.path.join('models', m)) if fs],
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'data'), ['simulation_pkg/data/sim.pt']),  # yolov8_node 기본 모델
    ],
    
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Jinsun-Lee',
    maintainer_email='012vision@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'sim_simulation_sender_node = simulation_pkg.simulation_sender_node:main',
            'camera_sim_node = simulation_pkg.camera_sim_node:main',
        ],
    },
)
