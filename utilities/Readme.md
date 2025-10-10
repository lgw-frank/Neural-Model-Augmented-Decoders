# Utilities Directory

This directory contains Python scripts for generating figures from the arXiv paper.

## Scripts Description

### `Combined_drawing.py`
- **Purpose**: Generates Fig. 10(b) on page 9 of the arXiv paper
- **Data Source**: Files in `./data` directory:
  - `drawing_bch127_99` for BCH (127,99) code
  - `drawing_bch127_64` for BCH (127,64) code
  - `drawing_rs155_125` for bianry image of RS (31,25) code

### `Average_num_TEPs_comparison.py`
- **Purpose**: Generates Fig. 11 on page 11 of the arXiv paper
- **Data Source**: `./data/average_num_TEPs_codes`

### `Complexity_comparison.py`
- **Purpose**: Generates Fig. 12 on page 11 of the arXiv paper
- **Data Source**: `./data/complexity_comparison_data`

## Important Notice

Some data in the data files may need to be manually collected from various log files or output files in varied packages of codes throughout the projects.
