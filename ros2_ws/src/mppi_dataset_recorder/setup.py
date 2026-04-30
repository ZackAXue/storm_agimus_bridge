from setuptools import find_packages, setup

package_name = "mppi_dataset_recorder"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages",
         ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/collect.launch.py"]),
        ("share/" + package_name + "/config", ["config/recorder_params.yaml"]),
    ],
    install_requires=["setuptools", "h5py", "numpy"],
    zip_safe=True,
    maintainer="cosmik",
    maintainer_email="clearlabnus@gmail.com",
    description="Passive recorder of pick-and-place trajectories for diffuser BC training.",
    license="Proprietary",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "recorder_node = mppi_dataset_recorder.recorder_node:main",
            "validate = mppi_dataset_recorder.validate:main",
            "inspect = mppi_dataset_recorder.inspect:main",
        ],
    },
)
