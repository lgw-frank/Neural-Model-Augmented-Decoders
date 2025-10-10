# -*- coding: utf-8 -*-
"""
TEP (Test Error Pattern) Comparison Plotting Module
"""

import matplotlib.pyplot as plt
import numpy as np
import ast,os
from matplotlib.ticker import LogFormatterSciNotation


def plot_tep_comparison(filename, snr_col='SNR', output_file=None):
    """
    Generate comparative plots of TEP data across different coding schemes.
    """ 
    # Initialize counters and data storage
    counter = 0
    tuple_lists = []
    
    # Read and process the data file
    with open(filename, 'r', encoding='utf-8') as file:
        for line in file:
            counter += 1
            if counter % 2 == 0:
                data_list = ast.literal_eval(line.strip())
                print(f"Processed data: {data_list}")
                tuple_lists.append(data_list)
    
    # Create figure and axis objects
    fig, ax = plt.subplots(figsize=(12, 7))
    tep_rows_num = len(tuple_lists)
    
    # Define coding scheme labels
    settings = [
        'LDPC (128,64) DDS2-10', 'LDPC (128,64) DDS2-100',
        'BCH (127,64) DDS2-10', 'BCH (127,64) DDS2-100',
        'BCH (127,99) DDS1-10', 'BCH (127,99) DDS1-100',
        'RS (31,25) DDS1-10', 'RS (31,25) DDS1-100'
    ]
    
    # Generate colors and markers
    colors = plt.cm.Set2(np.linspace(0, 1, tep_rows_num))
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']
    
    # Plot each coding scheme's data
    for i in range(tep_rows_num):
        color = colors[i % len(colors)]
        marker = markers[i % len(markers)]
        
        x_axis = [tuple_element[0] for tuple_element in tuple_lists[i]]
        y_axis = [tuple_element[1] for tuple_element in tuple_lists[i]]
        
        ax.plot(
            x_axis, y_axis, 
            marker=marker, color=color, linewidth=1.5, markersize=8,
            label=settings[i], markerfacecolor='white' if i > 5 else color,
            markeredgecolor=color, markeredgewidth=2
        )
    
    # Configure axis labels
    ax.set_xlabel('SNR (dB)', fontsize=16)
    ax.set_ylabel('Average Number of TEPs', fontsize=16)
    
    # Set logarithmic scale for y-axis
    ax.set_yscale('log')
    
    # Set axis limits
    ax.set_ylim(5e1, 5e3)
    ax.set_xlim(0.9, 4.5)
    
    # SOLUTION: Only label minimum, maximum, 10^2, and 10^3 with scientific notation
    # Define the specific tick positions we want to label
    tick_positions = [50, 100, 1000, 5000]  # min, 10^2, 10^3, max
    
    # Set only these specific ticks
    ax.set_yticks(tick_positions)
    
    # Use scientific notation formatter for the tick labels
    formatter = LogFormatterSciNotation()
    ax.yaxis.set_major_formatter(formatter)
       
    # For the cleanest look: only show 10^2 and 10^3 in scientific notation,
    # and show min/max as regular numbers
    custom_labels = ['50', '$10^{2}$', '$10^{3}$', r'$5\times10^3$']
    ax.set_yticklabels(custom_labels)
    
    # Add minor ticks for grid lines but don't label them
    ax.yaxis.set_minor_locator(plt.LogLocator(base=10.0, subs=np.arange(2, 10)*0.1))
    
    # Set x-axis ticks
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.5))
    ax.xaxis.set_minor_locator(plt.MultipleLocator(0.1))
    
    # Set tick label font sizes
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.tick_params(axis='both', which='minor', labelsize=14)
    
    # Configure grid
    ax.grid(True, alpha=0.9, linestyle='-', which='major')
    ax.grid(True, alpha=0.7, linestyle=':', which='minor')
    
    # Add legend
    ax.legend(loc='upper right', fontsize=14)
    
    # Optimize layout
    plt.tight_layout()
    
    # Save plot if output file specified
    if output_file:
        plt.savefig(output_file, dpi=1000, bbox_inches='tight')
        print(f"Plot successfully saved to {output_file}")
    
    # Display the plot
    plt.show()


if __name__ == "__main__":
    save_path = './figs'
    os.makedirs(save_path, exist_ok=True)
    plot_tep_comparison(
        filename='./data/average_num_TEPs_codes.txt',
        output_file=f'{save_path}/average_teps_comparison.png'
    )