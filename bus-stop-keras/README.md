## CS436/536 Experiment 3: Temperature Scaling

This experiment investigates how changing the temperature of softmax confidence estimates affects BUS-stop's stopping decisions and classification accuracy.

We evaluated temperatures of 0.5, 1.0, 2.0, and 5.0 using 10 random seeds (0–9).

### Running the Experiment

Run the following from `bus-stop-keras/` with the required dependencies and BERT checkpoint installed.

```bash
python main.py \
  --task SST-2 \
  --data_path bal/0 \
  --pt_model_checkpoint ./params/bert_tf/ \
  --epochs 50 \
  --T 5 \
  --n_base 1 \
  --batch_size 16 \
  --seed 0 \
  --temperature 2.0 \
  --unlabeled_fraction 1.0 \
  --log_prefix exp3_example_
```

Change `--temperature` and `--seed` to reproduce the different configurations.

A temperature of 1.0 represents the unmodified confidence calculation. Temperature scaling is applied to main-stage confidence estimates; the preliminary-stage reference distribution and class-similarity calculation are unchanged.

### Results

Individual training logs are available in `results/experiment3/`. The analysis script and summary CSV files are located in `bus-stop-keras/`.

# Keras-version

First, you need to download pre-trained parameters (See 'download_params.py').  
Below is an example code for BERT-base.  
````
# For the tensorflow version, 
# Refer to "https://github.com/google-research/bert" to download the pretrained parameters

# For the keras version,
# You can download pre-trained parameters as below.
# The file name must be "pytorch_model.bin".

import requests
URL = "https://cdn.huggingface.co/bert-base-uncased-pytorch_model.bin"
response = requests.get(URL)
open("./params/bert_base/pytorch_model.bin","wb").write(response.content)
````

We used Anaconda, and follows the below commands to implement the virtual enviroment.
````
conda create --name env_name python=3.6
conda activate env_name 
conda install -c anaconda tensorflow-gpu=2.2.0
conda install -c conda-forge transformers=3.3.1
conda install -c anaconda scikit-learn
conda install -c conda-forge dataclasses=0.7
conda install -c conda-forge sentencepiece=0.1.91
````

"setup_experiments.py" can generate five sample sets for each balanced and imbalanced setting (K=50) of SST-2 dataset. (Refer to the paper for detail about the experiments)  
````
python setup_experiments.py
````

After that, you can experiments with these settings.  
For example, if you want to use gpu0 and experiment with the balanced classification, then the command is as below. 
````
for t in {0..4}; do CUDA_VISIBLE_DEVICES=0 python main.py --task SST-2 --data_path bal/$t --seed $t --log_prefix bal_ --word_freeze True; done
````

If you want to use mult-gpu (0 and 1) and experiment with the imbalanced classification, then the command is as below.
````
for t in {0..4}; do CUDA_VISIBLE_DEVICES=0,1 python main.py --task SST-2 --data_path imbal/$t --seed $t --log_prefix imbal_ --word_freeze True; done
````

※ Experimental results can be found in 'logs' folder.
