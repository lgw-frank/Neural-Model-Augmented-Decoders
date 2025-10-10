import matplotlib.pyplot as plt
import numpy as np
import os
# Create the directory if it doesn't exist
os.makedirs('./figs/', exist_ok=True)
# Data for LDPC (128,64) NMS+MRB(4) scheme
ldpc_mrb_snr = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
ldpc_mrb_bops = [3e8, 2e8, 9e7, 2e7, 3e6, 2.3e5]

# Data for LDPC (128,64) NMS-DDS2-100 scheme
ldpc_dds_snr = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
ldpc_dds_bops = [1.6e7, 8.32e6, 3.5e6, 1.23e6, 4.69e5, 1.53e5]
# Data for BCH (127,99) HOSD scheme
hosd_snr = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
hosd_bops = [3e6, 8.8e5, 4.44e5, 1.36e5, 5.2e4, 2.94e4]

# Data for BCH (127,99) NMS-DDS1-10 scheme
nms_bch_snr = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
nms_bch_bops = [8e6, 6.3e6, 4.5e6, 3.1e6, 1.94e6, 1.24e6]

# Create the plot
plt.figure(figsize=(12, 7))
# Plot LDPC schemes
plt.semilogy(ldpc_mrb_snr, ldpc_mrb_bops, '^-', linewidth=2, markersize=8, label='LDPC (128,64) NMS+MRB(4)', color='blue')
plt.semilogy(ldpc_dds_snr, ldpc_dds_bops, 'v-', linewidth=2, markersize=8, label='LDPC (128,64) NMS-DDS2', color='purple')
# Plot BCH schemes
plt.semilogy(hosd_snr, hosd_bops, 'o-', linewidth=2, markersize=8, label='BCH (127,99) HOSD', color='magenta')
plt.semilogy(nms_bch_snr, nms_bch_bops, 's-', linewidth=2, markersize=8, label='BCH (127,99) NMS-DDS1-10', color='red')


# Customize the plot
plt.xlabel('SNR (dB)', fontsize=16)
plt.ylabel('Average Binary Operations (BOPS)', fontsize=16)
#plt.title('Decoding Complexity Comparison: BCH (127,99) vs LDPC (128,64)\nLogarithmic Scale', fontsize=14)
plt.legend(fontsize=14, loc='upper right')
plt.grid(True, which='both', linestyle='--', alpha=0.7)

# Set x-axis range to accommodate all data
plt.xlim(0.8, 4.7)
plt.xticks(np.arange(1.0, 4.6, 0.5))
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)

# Add value annotations for LDPC schemes (using appropriate scaling)
for i, (x, y) in enumerate(zip(ldpc_mrb_snr, ldpc_mrb_bops)):
    if y >= 1e9:
        annotation = f'{y/1e9:.1f}B'
    else:
        annotation = f'{y/1e6:.0f}M' if y >= 1e6 else f'{y/1e3:.0f}K'
    plt.annotate(annotation, (x, y), textcoords="offset points", 
                 xytext=(20,0), ha='center', fontsize=12, color='blue')

for i, (x, y) in enumerate(zip(ldpc_dds_snr, ldpc_dds_bops)):
    annotation = f'{y/1e6:.2f}M' if y >= 1e6 else f'{y/1e3:.0f}K'
    plt.annotate(annotation, (x, y), textcoords="offset points", 
                 xytext=(25,-5), ha='center', fontsize=12, color='purple')
    
# Add value annotations for BCH schemes
for i, (x, y) in enumerate(zip(hosd_snr, hosd_bops)):
    plt.annotate(f'{y/1e6:.2f}M', (x, y), textcoords="offset points", 
                 xytext=(0,-20), ha='center', fontsize=12, color='magenta')

for i, (x, y) in enumerate(zip(nms_bch_snr, nms_bch_bops)):
    plt.annotate(f'{y/1e6:.2f}M', (x, y), textcoords="offset points", 
                 xytext=(0,+15), ha='center', fontsize=12, color='red')



plt.tight_layout()
# Save the figure to file
filename = './figs/decoding_complexity_comparison.png'
plt.savefig(filename, dpi=1000, bbox_inches='tight')
print(f"Figure saved as: {filename}")
plt.show()