import numpy as np

from models import SFANet
from utils.preprocess import *
from utils.inference import run_tiled_inference

import argparse
import os
import sys
import yaml

import rasterio
import h5py as h5

import tqdm
from tqdm import trange

import glob

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('input', help='path to input tiff file or directory')
    parser.add_argument('output', help='path to output json file or directory')
    parser.add_argument('log', help='path to log directory')
    parser.add_argument('--bands', default='RGBN', help='input bands')
    parser.add_argument('--tile_size', type=int, default=2048, help='tile size')
    parser.add_argument('--overlap', type=int, default=16, help='overlap between tiles')

    args = parser.parse_args()

    params_path = os.path.join(args.log,'params.yaml')
    if os.path.exists(params_path):
        with open(params_path,'r') as f:
            params = yaml.safe_load(f)
            mode = params['mode']
            min_distance = params['min_distance']
            threshold_abs = params['threshold_abs'] if mode == 'abs' else None
            threshold_rel = params['threshold_rel'] if mode == 'rel' else None
    else:
        print(f'warning: params.yaml missing -- using default params')
        min_distance = 1
        threshold_abs = None
        threshold_rel = 0.2
    
    # find checkpoint (support both new and old naming)
    candidate_weights = [
        os.path.join(args.log,'weights.best.weights.h5'),
        os.path.join(args.log,'weights.best.h5'),
        os.path.join(args.log,'weights.best')
    ]
    weights_path = None
    for p in candidate_weights:
        if os.path.exists(p):
            weights_path = p
            break
    if weights_path is None:
        raise FileNotFoundError(f'No checkpoint found in {args.log}. Tried: {candidate_weights}')

    padded_size = args.tile_size + args.overlap*2
    preprocess = eval(f'preprocess_{args.bands}')
    training_model, model = SFANet.build_model((padded_size,padded_size,len(args.bands)),preprocess_fn=preprocess)
    # diagnostic checks before loading weights (helpful if load appears to hang)
    try:
        size = os.path.getsize(weights_path)
        print(f'Loading weights from {weights_path} (size={size//(1024*1024)} MB)')
    except Exception:
        print(f'Loading weights from {weights_path} (size=unknown)')

    # try opening the HDF5 file to ensure it's readable (this will fail fast if corrupted)
    try:
        with h5.File(weights_path,'r') as fh:
            print('HDF5 file opened successfully; keys:', list(fh.keys())[:10])
    except Exception as e:
        print('ERROR: could not open weights file with h5py:', e)
        raise

    print('Calling training_model.load_weights(...)')
    training_model.load_weights(weights_path)
    print('Weights loaded successfully')
    
    if os.path.isdir(args.input):
        os.makedirs(args.output,exist_ok=True)
        paths = sorted(glob.glob(os.path.join(args.input,'*.tif')) + glob.glob(os.path.join(args.input,'*.tiff')))
        pbar = tqdm.tqdm(total=len(paths))
        for input_path in paths:
            output_path = os.path.join(args.output,os.path.basename(input_path).split('.')[0]+'.json')
            if not os.path.exists(output_path):
                run_tiled_inference(model,input_path,output_path,
                                     min_distance=min_distance,
                                     threshold_abs=threshold_abs,
                                     threshold_rel=threshold_rel,
                                     tile_size=args.tile_size,
                                     overlap=args.overlap)
            pbar.update(1)
    else:
        run_tiled_inference(model,args.input,args.output,
                             min_distance=min_distance,
                             threshold_abs=threshold_abs,
                             threshold_rel=threshold_rel,
                             tile_size=args.tile_size,
                             overlap=args.overlap)

if __name__ == '__main__':
    main()
