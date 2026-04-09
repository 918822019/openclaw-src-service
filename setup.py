"""OpenClaw-W: Containerized AI Agent Framework."""

from pathlib import Path

from setuptools import find_packages, setup

setup(
    name="openclaw-w",
    version="0.1.0",
    description="安全、高效、易用的容器化 AI 智能体框架",
    long_description=Path("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.11",
    install_requires=[
        "docker>=7.0.0",
        "cryptography>=43.0.0",
        "pyyaml>=6.0",
        "fastapi[standard]>=0.111.0",
        "uvicorn>=0.30.0",
        "pydantic>=2.7.0",
        "tiktoken>=0.12.0",
        "httpx>=0.27.0",
        "websockets>=12.0",
        "lark-oapi>=1.4.11",
        "numpy>=1.24.0",
    ],
    entry_points={
        "console_scripts": [
            "openclaw=cli:main",
        ],
    },
)
