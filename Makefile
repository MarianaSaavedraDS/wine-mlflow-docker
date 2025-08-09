# Simple Makefile to run the trainer with different env vars

.PHONY: run_default run_high_trials run

# Run with default environment variables (N_TRIALS=20, CV_FOLDS=5, CV_N_JOBS=1)
run_default:
	@echo "Running trainer with default env vars: N_TRIALS=20, CV_FOLDS=5, CV_N_JOBS=1"
	N_TRIALS=20 CV_FOLDS=5 CV_N_JOBS=1 docker-compose up --build trainer

# Run with higher trials and more CV folds
run_high_trials:
	@echo "Running trainer with N_TRIALS=50, CV_FOLDS=10, CV_N_JOBS=4"
	N_TRIALS=50 CV_FOLDS=10 CV_N_JOBS=4 docker-compose up --build trainer

# Dynamic run with optional args, fallback to defaults if not provided
run:
	@echo "Running trainer with N_TRIALS=$(or ${n_trials},20), CV_FOLDS=$(or ${cv_folds},5), CV_N_JOBS=$(or ${cv_n_jobs},1)"
	N_TRIALS=$(or ${n_trials},20) CV_FOLDS=$(or ${cv_folds},5) CV_N_JOBS=$(or ${cv_n_jobs},1) docker-compose up --build trainer

# Usage:
# make run_default       # runs with default fixed values
# make run_high_trials   # runs with high trials/folds/n_jobs
# make run n_trials=30 cv_folds=7 cv_n_jobs=2  # runs dynamically with your values

