import matplotlib.pyplot as plt
import numpy as np
import glob,os,pickle
import matplotlib.patches as patches

def highlight_bar_segment(ax, center_x, center_y, segment_width,segment_height, 
                        ellipse_params=None,annotation_text=None,length_factor=1):
    default_ellipse = {
        'width_factor': 1.8,     
        'height_factor': 1.6,     
        'edgecolor': 'red',      
        'linestyle': '--',     
        'linewidth': 2,         
        'alpha': 0.8,            
        'fill': False
    }
    if ellipse_params:
       default_ellipse.update(ellipse_params)   
    ellipse = patches.Ellipse(
        (center_x, center_y),
        width=segment_width * default_ellipse['width_factor'],
        height=segment_height * default_ellipse['height_factor'],
        fill=default_ellipse['fill'],
        edgecolor=default_ellipse['edgecolor'],
        linestyle=default_ellipse['linestyle'],
        linewidth=default_ellipse['linewidth'],
        alpha=default_ellipse['alpha']
    )
    ax.add_patch(ellipse)
    
    if annotation_text:
        ax.annotate(annotation_text,
                   xy=(center_x, center_y),
                   xytext=(center_x + length_factor*segment_width, center_y-0.08),
                   arrowprops=dict(arrowstyle='->', color=default_ellipse['edgecolor'], lw=1.5),
                   fontsize=16,
                   #bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
                   ha='left', va='center')   
    return ellipse

def find_common_elements_ordered(lists):
    if len(lists) < 2:
        raise ValueError("At least two lists are required")
    common_elements = set(lists[0])
    for lst in lists[1:]:
        common_elements &= set(lst)
    result = []
    for element in lists[0]:
        if element in common_elements:
            indices = []
            for lst in lists:
                indices.append(lst.index(element))           
            result.append(indices)  
    return result

def symmetric_ticks_advanced(center, offset, n):
    if n <= 0:
        return []
    if n % 2 == 1:
        mid_index = n // 2
        start = center - mid_index * offset
    else:  
        start = center - (n/2 - 0.5) * offset
    ticks = [start + i * offset for i in range(n)]   
    return ticks
    
def read_files_with_prefix_glob(directory, prefix):
    files_content_tuple_list= []
    pattern = os.path.join(directory, f"{prefix}*")
    for filepath in glob.glob(pattern):
        if os.path.isfile(filepath):
            filename = os.path.basename(filepath)
            try:
                with open(filepath, 'rb') as f:
                    snr_list = pickle.load(f)
                    proportion_list = pickle.load(f)
                    average_iterations_list = pickle.load(f) 
                    tuple_content = (snr_list,average_iterations_list,proportion_list,filename)
                    files_content_tuple_list.append(tuple_content)
            except Exception as e:
                print(f"Reading in {filename} error: {e}")
    return files_content_tuple_list
    
def plot_and_save_multiple_snr_proportions(tuple_list, title="Iteration Proportions Comparison", 
                                          save_path=None, filename="iteration_proportions_comparison.png"):
    # Create the plot
    plt.rc('xtick', labelsize=14)
    plt.rc('ytick', labelsize=14)
    relax_factor = 1.5
    fig, ax1 = plt.subplots(figsize=(10, 7))  
    ax2 = ax1.twinx()  # Create secondary y-axis for average iterations
    SNRs_list = []
    average_iterations_list = []
    proportion_list = []
    code_info_list = []
    curves_num = len(tuple_list)
    for tuple_element in tuple_list:
        SNRs_list.append(tuple_element[0])
        average_iterations_list.append(tuple_element[1])
        proportion_list.append(tuple_element[2])
        code_info_list.append(tuple_element[3])
    index_list = find_common_elements_ordered(SNRs_list)
    x_positions = np.arange(len(index_list))
    offset = 1./(relax_factor*curves_num)
    width = 0.7*offset
    position_ticks = []
    for position in x_positions:
        ticks = symmetric_ticks_advanced(position,offset,curves_num)
        position_ticks.append(ticks)
        
    #common label elements
    sorted_keys = [element[0] for element in proportion_list[0][index_list[0][0]]] 
    labels = [f'$I_t$-{k}' for k in sorted_keys] 
    # Create colors
    colors = plt.cm.tab20(np.linspace(0, 1, len(sorted_keys)))
    curve_colors = ['teal','magenta','blue']
    curve_labels = ['cd1','cd2','cd3']
    # Plot each SNR
    snr_values = [round(SNRs_list[0][element[0]],2) for element in index_list]  
    # Customize the primary axis (proportions)
    ax1.set_xlabel('$E_b/N_0$ (dB)', fontsize=16) 
    ax2.set_xticks(x_positions)
    ax2.set_xticklabels([f'{snr}' for snr in snr_values], fontsize=16)
    ax2.set_ylim(0, 1)
    ax2.tick_params(axis='y', labelcolor='blue')
    # Customize the secondary axis (average iterations)
    ax1.set_ylabel('Average Number of Iterations', fontsize=16, color='black')
    ax1.tick_params(axis='y', labelcolor='black')   
    # Set appropriate y-limits for average iterations
    ax1.set_ylim(sorted_keys[0],sorted_keys[-1])        
    
    # Get all unique iteration keys across all SNR data
    for curve_index in range(curves_num):
        proportion_curve = proportion_list[curve_index]
        for i,index_tuple in enumerate(index_list):
            counter = proportion_curve[index_tuple[curve_index]]
            bottom = 0      
            for j,key in enumerate(sorted_keys):
                prop = counter[key][1] 
                ax2.bar(position_ticks[i][curve_index], prop, width, bottom=bottom, 
                      color=colors[j], label=labels[j] if (i+curve_index) == 0 else "", 
                      alpha=0.5, edgecolor='black',linewidth=1.0)
                
                # Add percentage labels for significant segments
                if prop > 0.2:  # Only label segments > 5%
                    ax2.text(position_ticks[i][curve_index], bottom + prop/2, f'{prop:.0%}', 
                           ha='center', va='center', fontsize=12,rotation=90,
                           color='black')
                bottom += prop
        # Plot average iterations line on secondary axis
        average_index_list = [tuple_element[curve_index] for tuple_element in index_list]
        average_list = [average_iterations_list[curve_index][i] for i in average_index_list]
        ax1.plot(x_positions, average_list, 'o-', color = curve_colors[curve_index],linewidth=1.5, label=curve_labels[curve_index],markersize=8) 
        if curve_index == 0:
            # Add legend
            ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title='Iterations', fontsize=14)           
            ax1.grid(True, alpha=0.5, axis='y', linestyle='-') 
    
    #Add legend for codes (bottom right)
    code_legend = ax1.legend(
                            bbox_to_anchor=(1.05, 0.4), 
                            loc='upper left', 
                            title='Codes', 
                            fontsize=14)
    
    ax1.add_artist(code_legend)

    highlight_bar_segment(
                    ax2,
                    center_x=-0.23,
                    center_y=0.45,
                    segment_width=width,
                    segment_height = 0.5*width,
                    ellipse_params={
                        'edgecolor': curve_colors[0],
                        'width_factor': 1.6,
                        'height_factor': 0.4
                    },
                    annotation_text='cd1',
                    length_factor=3.9
                )   
    highlight_bar_segment(
                    ax2,
                    center_x=0.01,
                    center_y=0.3,
                    segment_width=width,
                    segment_height = 0.5*width,
                    ellipse_params={
                        'edgecolor': curve_colors[1],
                        'width_factor': 1.6,
                        'height_factor': 0.4
                    },
                    annotation_text='cd2',
                    length_factor=2.3
                ) 
    highlight_bar_segment(
                    ax2,
                    center_x=0.24,
                    center_y=0.15,
                    segment_width=width,
                    segment_height = 0.5*width,
                    ellipse_params={
                        'edgecolor': curve_colors[2],
                        'width_factor': 1.6,
                        'height_factor': 0.4
                    },
                    annotation_text='cd3',
                    length_factor = 0.8
                )  
    # Adjust layout to make room for legend
    plt.tight_layout()  
    # Save the figure
    if save_path is not None:
        # Create directory if it doesn't exist
        os.makedirs(save_path, exist_ok=True)
        full_path = os.path.join(save_path, filename)
    else:
        full_path = filename   
    # Save in high resolution for publications/reports
    plt.savefig(full_path, dpi=1000, bbox_inches='tight', facecolor='white')
    print(f"Chart saved to: {full_path}")
    plt.show()
    return full_path

drawing_path = './data'
prefix = 'drawing'
drawing_tuple_list = read_files_with_prefix_glob(drawing_path,prefix)
# Create the directory if it doesn't exist
save_path = './figs/'
os.makedirs(save_path, exist_ok=True)
filename = 'joint_drawing_bch_rs_codes.png'
plot_and_save_multiple_snr_proportions(drawing_tuple_list,save_path=save_path,filename=filename) 
