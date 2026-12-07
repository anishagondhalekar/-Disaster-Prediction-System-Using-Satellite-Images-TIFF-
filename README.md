## Urban Tree Detection ##

This repository provides code for training and evaluating a convolutional neural network (CNN) to detect tree in urban environments with aerial imagery. The CNN takes multispectral imagery as input and outputs a confidence map indicating the locations of trees. The individual tree locations are found by local peak finding. In our study site in Southern California, we determined that, using our trained model, 73.6% of the detected trees matched to actual trees, and 73.3% of the trees in the study area were detected.

### Installation ###

The model is implemented with Tensorflow 2.4.1.  We have provided an `environment.yml` file so that you can easily create a conda environment with the dependencies installed:

    conda env create 
    conda activate urban-tree-detection

### Dataset ###

The data used in our paper can be found in [a separate Github repository](https://github.com/jonathanventura/urban-tree-detection-data/).

To prepare a dataset for training and testing, run the `prepare.py` script.  You can specify the bands in the input raster using the `--bands` flag (currently `RGB` and `RGBN` are supported.)

    python3 -m scripts.prepare <path to dataset> <path to hdf5 file> --bands <RGB or RGBN>

### Training ###

To train the model, run the `train.py` script.

    python3 -m scripts.train <path to hdf5 file> <path to log directory>

### Hyperparameter tuning ###

The model outputs a confidence map, and we use local peak finding to isolate individual trees.  We use the Optuna package to determine the optimal parameters of the peaking finding algorithm.  We search for the best of hyperparameters to maximize F-score on the validation set.

    python3 -m scripts.tune <path to hdf5 file> <path to log directory>

### Evaluation on test set ###

Once hyperparameter tuning finishes, use the `test.py` script to compute evaluation metrics on the test set.

    python3 -m scripts.test <path to hdf5 file> <path to log directory> 

### Inference on a large raster ###

To detect trees in rasters and produce GeoJSONs containing the geo-referenced trees, use the `inference.py` script.  The script can process a single raster or a directory of rasters.

    python3 -m scripts.inference <input tiff or directory> \
                                 <output json or directory> \
                                 <path to log directory> \
                                 --bands <RGB or RGBN>
