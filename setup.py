from glob import glob

from setuptools import find_packages, setup

package_name = 'final_project'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/maps', glob('maps/*.png')),
        ('share/' + package_name + '/goals', glob('goals/*.txt')),
        ('share/' + package_name + '/worlds', glob('worlds/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='vig',
    maintainer_email='vb2328@rit.edu',
    description='Localization, planning and control for a Pioneer on the Golisano 3rd floor',
    license='Apache-2.0',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'localizer = final_project.localization.localizer_node:main',
            'mission = final_project.navigation.mission_node:main',
            'run = final_project.tools.run:main',
            'plan_viewer = final_project.tools.plan_viewer:main',
            'calibrate_odom = final_project.tools.calibrate_odom:main',
        ],
    },
)
