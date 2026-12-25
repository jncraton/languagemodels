import setuptools

with open("readme.md", "r") as fh:
    long_description = fh.read()

setuptools.setup(
    name="languagemodels",
    version="1.0.2",
    author="Jon Craton",
    author_email="jon@joncraton.com",
    description="Simple inference for large language models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/jncraton/languagemodels",
    packages=setuptools.find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.10',
    install_requires=[
        "huggingface_hub",
        "ctranslate2>=4.6.3",
        "tokenizers<1.0",
        "requests",
       ],
)