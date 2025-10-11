# -*- coding: utf-8 -*-
import numpy as np
#np.set_printoptions(threshold=np.inf)
np.set_printoptions(precision=5)
#import matplotlib
import sys,os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress INFO messages
import globalmap as GL
import ms_test as Decoder_module

# Belief propagation using TensorFlow.Run as follows:
# python main.py 0 1.5 3 5 100 1000 10 FG-LDPC273_191 FG-LDPC273_191.g.mat SNNMS/NNMS  191
#          1 2  3 4  5  6  7   8         9          10     11
sys.argv = "python 2.0 4.5 6 100 100 4 Hopt_RS_15_13_1_192ones.alist NMS-1".split()

GL.global_setting(sys.argv)  

decoder_type = GL.get_map('selected_decoder_type')

if decoder_type != 'SPA':
    #initial setting for restoring model
    restore_info_list = GL.logistic_setting()
    NMS_model = Decoder_module.Decoding_model()
    NMS_model = GL.retore_nms_model(NMS_model,restore_info_list[0])
    UDE_model = Decoder_module.conv_undetected()
    UDE_model = GL.retore_ude_model(UDE_model,restore_info_list[1])    
else:
    test_Model = Decoder_module.Decoding_model()

# the training/testing paramters setting when selected_decoder_type= Combination of VD/VS/SL,HD/HS/SL
unit_batch_size = GL.get_map('unit_batch_size')
code = GL.get_map('code_parameters')
n_dims = code.n
snr_lo = round(GL.get_map('snr_lo'),2)
snr_hi = round(GL.get_map('snr_hi'),2)
snr_num = GL.get_map('snr_num')
SNRs = np.linspace(snr_lo,snr_hi,snr_num)
log_filename = GL.log_setting()

#passing the step of restoring decoding with saved parameters for types of SPA or MS
soft_margin = GL.get_map('soft_margin')
FER_list = []
BER_list = []
False_P_list = []
False_N_list = []

# Header for console output
print("\n" + "="*60)
print(f"{'Performance Metrics Analysis':^60}")
print(f"{'Soft Margin: '+str(soft_margin):^60}")
print("="*60)

for snr in SNRs:
    sigma = np.sqrt(1. / (2 * (float(code.k)/float(code.n)) * 10**(snr/10)))
    GL.set_map('noise_standard_variance', sigma)
    metric_list = Decoder_module.post_process4dia_samples(snr, NMS_model, UDE_model)
    [average_FER, average_BER, fals_p_rate, fals_n_rate, num_samples] = metric_list
    
    snr = round(snr, 2)
    # Store data with consistent precision
    FER_list.append(float(f"{average_FER.numpy():.5f}"))
    BER_list.append(float(f"{average_BER.numpy():.5f}"))
    False_P_list.append(round(fals_p_rate, 5))
    False_N_list.append(round(fals_n_rate, 5))
    
    # Write detailed per-SNR log
    with open(log_filename, 'a+') as f:
        f.write(f"\n{' SNR: '+str(snr)+'dB ':-^60}\n")
        f.write(f"| {'FER:':<15} {average_FER:.5f}\n")
        f.write(f"| {'BER:':<15} {average_BER:.5f}\n")
        f.write(f"| {'False Pos:':<15} {fals_p_rate:.5f}\n")
        f.write(f"| {'False Neg:':<15} {fals_n_rate:.5f}\n")
        f.write("-"*60)

# Formatting functions with visual enhancements
def format_detailed(title, values, snrs, unit="dB"):
    print(f"\n{title:-^60}")
    for snr, val in zip(snrs, values):
        print(f"| {snr:>5}{unit}: {val:.5f}")

def format_summary(title, values):
    print(f"\n{title:-^60}")
    print("[" + ", ".join([f"{x:.5f}" for x in values]) + "]")

# Console output
format_detailed(" FER by SNR ", FER_list, SNRs)
format_summary(" FER Summary ", FER_list)

format_detailed(" BER by SNR ", BER_list, SNRs)
format_summary(" BER Summary ", BER_list)

format_detailed(" False Positive Rate by SNR ", False_P_list, SNRs)
format_summary(" False Positive Summary ", False_P_list)

format_detailed(" False Negative Rate by SNR ", False_N_list, SNRs)
format_summary(" False Negative Summary ", False_N_list)

# Final log file summary
with open(log_filename, 'a+') as f:
    f.write(f"\n\n{' Final Summary ':=^60}\n")
    f.write(f"{'Soft Margin: '+str(soft_margin):^60}\n")
    f.write("-"*60 + "\n")
    f.write("FER:    [" + ", ".join([f"{x:.5f}" for x in FER_list]) + "]\n")
    f.write("BER:    [" + ", ".join([f"{x:.5f}" for x in BER_list]) + "]\n")
    f.write("F_Pos:  [" + ", ".join([f"{x:.5f}" for x in False_P_list]) + "]\n")
    f.write("F_Neg:  [" + ", ".join([f"{x:.5f}" for x in False_N_list]) + "]\n")
    f.write("="*60 + "\n")

print("\n" + "="*60)
print(f"{' Analysis Complete ':=^60}")
print("="*60 + "\n")