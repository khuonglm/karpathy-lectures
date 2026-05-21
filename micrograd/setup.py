import setuptools

setuptools.setup(
    name="micrograd",
    version="0.2.0",
    author="Khuong Le",
    author_email="lemanhkhuong2611@gmail.com",
    description="A tiny scalar-valued autograd engine with a small PyTorch-like neural network library on top. This is implemented by Karpathy instruction video.",
    packages=setuptools.find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.6',
)
