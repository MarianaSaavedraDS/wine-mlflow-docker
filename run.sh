#!/bin/bash

# Default env vars - you can override by passing params
N_TRIALS=${1:-20}
CV_FOLDS=${2:-5}
CV_N_JOBS=${3:-1}

echo "Running training with N_TRIALS=$N_TRIALS, CV_FOLDS=$CV_FOLDS, CV_N_JOBS=$CV_N_JOBS"

# Run docker-compose with these env vars set, rebuilding the trainer image just in case
N_TRIALS=$N_TRIALS CV_FOLDS=$CV_FOLDS CV_N_JOBS=$CV_N_JOBS docker-compose up --build trainer
