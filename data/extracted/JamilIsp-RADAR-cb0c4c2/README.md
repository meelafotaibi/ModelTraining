# RADAR: A Realistic Dataset for Advancing Ransomware Detection
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.14542547.svg)](https://doi.org/10.5281/zenodo.14542547)
## Overview

### Note: Code to be dropped into this repo after publication

This repository accompanies the paper "RADAR: A Realistic Dataset for Advancing Ransomware Detection and Mitigation Strategies" and provides valuable resources for researchers and practitioners focused on ransomware detection using machine learning. The RADAR dataset is structured as a continuous stream of Sysmon logs, combining ransomware events with benign activities to reflect realistic scenarios. Captured in a lab environment using Windows 11, Sysmon, and Elasticsearch, the dataset is ideal for training and testing incremental learning algorithms on a data stream. It includes gradual and abrupt drift scenarios and imbalanced datasets, which better represent real-world conditions where ransomware attacks are rare compared to benign activities. Additionally, the repository includes scripts for preprocessing, feature extraction, and evaluation, enabling the development and benchmarking of ransomware detection models in practical and dynamic environments.

## Citation
If you use this dataset, please cite this work:

```bib
@article{radar2024,
  title={RADAR: A Realistic Dataset for Advancing Ransomware Detection and Mitigation Strategies},
  author={Jamil Ispahany, Oscar Blessed Deho, Md Rafiqul Islam, M. Arif Khan, Md Zahidul Islam},
  year={2024},
  publisher={Charles Sturt University and Cyber Security Cooperative Research Centre}
}
```

## Features

- Comprehensive Dataset: Over 400,000 Sysmon events collected from multiple ransomware families and benign programs
- Realistic Environment: Logs generated using a controlled, virtualised environment simulating real-world scenarios
- Addressing Challenges: 
    - Handles data drift and class imbalance
    - Supports reproducible research for incremental and real-time learning
- Advanced Techniques:
    - Feature engineering for dynamic analysis
    - FastText for vectorising system events
- Evaluation Framework: Scripts for evaluating models with metrics such as F2-score for imbalanced datasets

## Dataset
### Highlights

- Event Count: 413,556 events (302,260 benign, 111,296 ransomware-related)
- Ransomware Families: Includes Akira, BlackBasta, LockBit, Medusa, and more
- Feature Set: 48 extracted features and 19 engineered features to capture behavioral distinctions between ransomware and benign software
- Drift Simulation: Datasets include abrupt and gradual concept drift scenarios

### Structure

- Drift Dataset: Designed for incremental learning evaluation
- Imbalanced datasets: For testing under different ransomware-to-benign ratios.

### Tools and frameworks

- [Sysmon](https://learn.microsoft.com/en-us/sysinternals/downloads/sysmon) - Used for logging detailed system events.
- [Winlogbeat](https://www.elastic.co/beats/winlogbeat) - For real-time log forwarding to a central server.
- [Elasticsearch, Logstash, Kibana (ELK)](https://www.elastic.co/elastic-stack) - Centralised data storage, processing, and visualization.
- [FastText](https://fasttext.cc/) - For feature vectorisation.
- Machine Learning:
    - [River](https://riverml.xyz/latest/) - Online learning framework
    - [TensorFlow](https://www.tensorflow.org/) - Deep learning
    - [Python](https://www.python.org/) - Surely you know what this is!

## File locations and contents

### Raw log locations and contents
- The raw logs harvested from Sysmon can be found in the `raw-logs` folder and contain compressed csv files (into a zip file). 
    - The `raw-logs/drift-dataset` folder is the drift-dataset before fasttext processing or the creation of engineered features.  
    - The `raw-logs/goodware` folder contains the goodware events only (benign activity)
    - the `raw-logs/imbalanced-dataset` contains the imbalanced datasets (one file with a 5:95 ratio of ransomware to goodware and the other with a ratio of 10:90) before fasttext preprocessing or creation of engineered features
    - The `raw-logs/ransomware` folder contains the raw extracts of ransomware samples from Sysmon/Elasticsearch before fasttext processing or the creation of engineered featrures. The naming convention of each file is <ransomware>-<SHA-256 hash>. Each file can be searched for on VirusTotal using the SHA-256 hash. For example: <https://www.virustotal.com/gui/file/0c662d28268514fabc7129fd14d6e3e9d7df29261a861bcf8aab1f318bb8e7d0>
    
---
**NOTE**

The `target-class-name` and `target-class` columns in each file are manually entered for training the ML models and not derived from the Sysmon logs. These columns can be removed if required but have been included in each file.

---

### Dataset locations and contents
- The main datasets are as follows:
    - `dataset-drift.zip` contains a dataset with both benign and ransomware Sysmon events. This file contains 3 phases (balanced, abrupt drift and gradual drift). More information can be found in the cited paper above.
    - `dataset-imbalanced-5.zip` contains a dataset with 5% ransomware events and 95% benign events. The ransowmare samples contain a mix of Akira, BlackBasta, CyberVolk, LockBit, Lynx, Medusa and Meow ransomware families. The ransomware event clusters have been placed in random locations throughout the dataset. 
    - `dataset-imbalanced-10.zip` contains a dataset with 10% ransomware events and 90% benign events.
- Each zip file contains the following:
    - `<dataset-type>-engineered.zip` which contains only the engineered features built using the engineered-features script
    - `<dataset-type>-fasttext.zip` which contains the fasttext word embeddings of the raw files
    - `<dataset-type>-all.zip` which contains both the fasttext word embeddings of the raw file and the engineered features in one file.

## Usage 
### Scripts
- The scripts used for pre-processing the files have been included for reference:
    - `random-insert.py` - This script will take each ransomware log and randomally insert it into the 'goodware.csv' file. All csv files must be in the same folder (only include the csv files to be merged)
    - `amend-timestamp.py` - Since all the logs have been extracted at different times, this script amends the timestamp to simulate a continuous logstream. The time distance remains intact. 
    - `engineered-features.ipynb` - The script written by 'Oscar Blessed Deho', converts creates 19 engineered features from raw log files. This is presented as a python notebook.
    
### Usage
- `python scriptname.py` to run the python files
- `engineered-features.ipynb` can be opened in Google Collab. This requires a google drive account to store files. 
    - The folder structure `/content/drive/MyDrive/Colab Notebooks/paper` needs to be available. 
    - The csv file must be in the `paper` directory.
    - The finalised file will be copied to the `paper/Engineered-Features` folder

## License

This work is licensed under a CC BY 4.0 license.