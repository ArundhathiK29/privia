"""
Setup script for PriviaCam - Intelligent Face Privacy System
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read the README file
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding='utf-8')

# Read requirements
requirements = []
with open('requirements.txt', 'r') as f:
    for line in f:
        line = line.strip()
        if line and not line.startswith('#'):
            # Remove platform-specific dependencies
            if ';' in line:
                line = line.split(';')[0].strip()
            requirements.append(line)

setup(
    name="privia-cam",
    version="1.0.0",
    author="PriviaCam Team",
    author_email="contact@priviacam.com",
    description="Intelligent Face Privacy System with real-time anonymization",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/priviacam/privia-cam",
    project_urls={
        "Bug Tracker": "https://github.com/priviacam/privia-cam/issues",
        "Documentation": "https://github.com/priviacam/privia-cam/wiki",
        "Source Code": "https://github.com/priviacam/privia-cam",
    },
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: End Users/Desktop",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Multimedia :: Video :: Capture",
        "Topic :: Security",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.10",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-asyncio>=0.21.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
        ],
        "gpu": [
            "onnxruntime-gpu>=1.16.0",
            "opencv-contrib-python>=4.8.0",
        ],
        "docs": [
            "sphinx>=7.0.0",
            "sphinx-rtd-theme>=1.3.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "privia-cam=src.app:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.yaml", "*.yml", "*.json", "*.txt", "*.md"],
    },
    keywords=[
        "face recognition",
        "privacy",
        "anonymization",
        "computer vision",
        "real-time",
        "streamlit",
        "opencv",
        "mediapipe",
    ],
    zip_safe=False,
)
