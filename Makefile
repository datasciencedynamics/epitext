# Makefile
# ------------------------------------------------------------------------------
# GLOBALS
# ------------------------------------------------------------------------------
PROJECT_NAME = textprev
PYTHON_VERSION = 3.12
PYTHON_INTERPRETER = python
VENV_DIR = textprev_venv
CONDA_ENV_NAME = conda_312

# ------------------------------------------------------------------------------
# COMMANDS
# ------------------------------------------------------------------------------

## Show how to create the base conda environment
.PHONY: create_conda_env
create_conda_env:
	@echo "Run 'conda create -n $(CONDA_ENV_NAME) python=$(PYTHON_VERSION)' to create conda environment"

## Create the venv on top of the active conda env
.PHONY: create_venv
create_venv:
	$(PYTHON_INTERPRETER) -m venv $(VENV_DIR)
	@echo "Virtual environment created in $(VENV_DIR)"

## Show how to activate the venv
.PHONY: activate_venv
activate_venv:
	@echo "Run 'conda deactivate' to deactivate the $(CONDA_ENV_NAME) conda environment"
	@echo "Run 'source $(VENV_DIR)/bin/activate' to activate the virtual environment"

## Remove the venv
.PHONY: clean_venv
clean_venv:
	rm -rf $(VENV_DIR)
	@echo "Virtual environment removed"

## Install the package in editable mode with dev tools
.PHONY: requirements
requirements:
	$(PYTHON_INTERPRETER) -m pip install -U pip
	$(PYTHON_INTERPRETER) -m pip install -r requirements.txt

#################################################################################
# PROJECT RULES                                                                 #
#################################################################################

## Run the tests
.PHONY: test
test:
	$(PYTHON_INTERPRETER) -m pytest -v

## Run the tests with a coverage report
.PHONY: coverage
coverage:
	$(PYTHON_INTERPRETER) -m pytest --cov=textprev --cov-report=term-missing

## Build the sdist and wheel into dist/
.PHONY: build
build:
	$(PYTHON_INTERPRETER) -m build

## Delete build artifacts and caches
.PHONY: clean
clean:
	rm -rf build dist src/*.egg-info .pytest_cache .coverage
	find src tests -type d -name "__pycache__" -prune -exec rm -rf {} +

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
