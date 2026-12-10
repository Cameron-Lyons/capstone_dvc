# capstone_dvc

DVC pipeline for the capstone project.

## Data dictionary

The [data dictionary](https://docs.google.com/spreadsheets/d/1zeb8JD0RaTaUtkjTXAZmVqrpB3_2gyF398JeSuLOOiI/edit?usp=sharing) describes the column types in the final CSV output.

## Instructions

Set `CENSUS_API_KEY` to a Census Bureau API key before running the pipeline, then run `dvc repro`.

## Modeling workflow

Run the modeling scripts in order:

1. `prep.py`
2. `text_regs.py`
3. `image_reg.py`
4. `final_reg.py`

## Disk usage

The pipeline generates large output files, especially the listing images downloaded by `prep.py`. Total disk usage may exceed 10 GB.
