from setuptools import setup

package_name = 'assignment1'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={
        'console_scripts': [
            'cylinder_processor = assignment1.cylinder_processor:main',
        ],
    },
)
