# -*- coding: utf-8 -*-
import time
T1 = time.time()
import numpy as np
np.set_printoptions(precision=3)
#import matplotlib
import sys
import globalmap as GL
import training_stage as Training_module
 
# Belief propagation using TensorFlow.Run as follows:
    
sys.argv = "python 3.0 3.0 100 100 4 Hopt_RS_15_13_1_192ones.alist NMS-1".split()
#sys.argv = "python 2.8 4.0 25 8000 10 wimax_1056_0.83.alist ANMS".split() 
#setting a batch of global parameters
GL.global_setting(sys.argv)    
  
#initial setting for restoring model
restore_info_list = GL.logistic_setting()
#training for the NMS optimization
NMS_model = Training_module.training_stage(restore_info_list[0])  
#query all parity-check passed samples including undetected samples, and training model to classify them
if GL.get_map('acquire_undetected_samples'):
    Training_module.post_process_input(NMS_model)
else:
    UDE_model = Training_module.train_undetected_error(restore_info_list[1])   
    Training_module.post_process4dia_samples(NMS_model,UDE_model)

T2 =time.time()
print('Running time:%s seconds!'%(T2 - T1))