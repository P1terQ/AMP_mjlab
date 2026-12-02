"""Installation script for the AMP_mjlab source and vendored RSL-RL package."""

from setuptools import find_packages, setup

# Minimum dependencies required prior to installation
INSTALL_REQUIRES = [
    "mjlab==1.4.0",
]

# Installation operation
setup(
    name="wbc_mjlab",
    # Install task modules and the vendored rsl_rl fork from an installed checkout.
    packages=find_packages(include=("src", "src.*", "rsl_rl", "rsl_rl.*")),
    version="0.0.1",
    install_requires=INSTALL_REQUIRES,
)
