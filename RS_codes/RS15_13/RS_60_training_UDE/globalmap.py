"""
Created on Thu Nov 11 23:58:09 2021

@author: Administrator
"""# dictionary operations including adding,deleting or retrieving
import os
import tensorflow as tf
from tensorflow import keras
import fill_matrix_info as Fill_matrix
import read_TFdata as Reading
map = {}
def set_map(key, value):
    map[key] = value
def del_map(key):
    try:
        del map[key]
    except KeyError :
        print ("key:'"+str(key)+"' non-existence")
def get_map(key):
    try:
        if key in "all":
            return map
        return map[key]
    except KeyError :
        print ("key:'"+str(key)+"' non-existence")

#global parameters setting
def global_setting(argv):
    #command line arguments
    set_map('snr_lo', float(argv[1]))
    set_map('snr_hi', float(argv[2]))
    set_map('unit_batch_size', int(argv[3]))
    set_map('num_batch_train', int(argv[4]))
    set_map('num_iterations', int(argv[5]))
    set_map('H_filename', argv[6])
    set_map('selected_decoder_type', argv[7])
    
    # the training/testing paramters setting for selected_decoder_type
    set_map('loss_process_indicator', True)
    set_map('ALL_ZEROS_CODEWORD_TRAINING', False)
    set_map('loss_coefficient',5)
    
    set_map('epochs',100)
    set_map('initial_learning_rate', 0.01)
    set_map('decay_rate', 0.95)
    set_map('decay_step', 500)
    
    set_map('nms_termination_step',500)
    set_map('ude_termination_step',5000)
    
    set_map('regular_matrix',False)
    set_map('generate_extended_parity_check_matrix',True)
    set_map('original_NMS_indicator',False)
    
    set_map('reduction_iteration',4)    
    set_map('redundancy_factor',2)
    set_map('num_shifts',5)
    
    #store it onto global space
    set_map('print_interval',50)
    set_map('record_interval',50)

    set_map('extend_F',4)  #depending on chosen code
    
    set_map('acquire_undetected_samples',False)
    
    set_map('soft_margin',0.3)
    set_map('penalty_weight',1)
    set_map('prefix_str','rs')
    set_map('weight_ratio',[0.4, 0.1])
    #filling parity check matrix info
    H_filename = get_map('H_filename')
    code = Fill_matrix.Code(H_filename)
    set_map('code_parameters', code)
    
def logistic_setting():
    prefix_str = get_map('prefix_str')
    n_iteration = get_map('num_iterations')
    decoder_type = get_map('selected_decoder_type')
    reduction_iteration = get_map('reduction_iteration')
    redundancy_factor = get_map('redundancy_factor')    
    basic_dir = './ckpts/'+decoder_type+'/'+str(n_iteration)+'th'+'/'
    basic_dir = basic_dir+'IF'+str(reduction_iteration)+'-'+str(redundancy_factor)+'/'
    ckpts_dir_par = basic_dir+'par/'
    #create the directory if not existing
    if not os.path.exists(ckpts_dir_par):
        os.makedirs(ckpts_dir_par) 
        
    ckpt_nm1 = f'{prefix_str}-ckpt'        #for NMS
    ckpts_dir1 = basic_dir+ckpt_nm1      
    restore_step1 = 'latest'  
    restore_info1 = [ckpts_dir1,ckpt_nm1,ckpts_dir_par,restore_step1]
        
    ckpt_nm2 = f'{prefix_str}-undetected-ckpt'   #for undetected samples
    ckpts_dir2 = basic_dir+ckpt_nm2 
    restore_step2 = ''
    restore_info2 = [ckpts_dir2,ckpt_nm2,ckpts_dir_par,restore_step2]
    
    restore_info_list = [restore_info1, restore_info2]
    return restore_info_list

def base_dataset(code, unit_batch_size):
    prefix_str = get_map('prefix_str')
    code_length = code.n
    snr_lo = round(get_map('snr_lo'), 2)
    snr_hi = round(get_map('snr_hi'), 2)
    data_dir = f'../Training_data_gen_{code_length}/data/snr{snr_lo}-{snr_hi}dB/'
    file_name = f'{prefix_str}-train-allzero.tfrecord' if get_map('ALL_ZEROS_CODEWORD_TRAINING') else f'{prefix_str}-train-nonzero.tfrecord'
    file_path = data_dir + file_name
    return Reading.data_handler(code_length, file_path, unit_batch_size).cache()  # no cache yet

def build_training_dataset(code, unit_batch_size):
    dataset = base_dataset(code, unit_batch_size)
    return dataset.shuffle(10000).repeat().prefetch(tf.data.AUTOTUNE)

def data_setting(code,unit_batch_size,input_file_name,feature_indicator='zero', suffix_dir=False):
    #training data directory
    code_length = code.n
    snr_lo = round(get_map('snr_lo'),2)
    snr_hi = round(get_map('snr_hi'),2)
    n_iteration = get_map('num_iterations')
    data_dir = '../Training_data_gen_'+str(code_length)+'/data/snr'+str(snr_lo)+'-'+str(snr_hi)+'dB/'
    decoder_type = get_map('selected_decoder_type')
    gen_data_dir = data_dir + str(n_iteration)+'th/'+decoder_type+'/'
    if not os.path.exists(gen_data_dir):
      os.makedirs(gen_data_dir)
    if suffix_dir:
        data_dir = gen_data_dir
    # reading in training/validating data;make dataset iterator
    file_dir = data_dir+input_file_name
    dataset_train = Reading.data_handler(code_length,file_dir,unit_batch_size,feature_indicator)
    #preparing batch iterator of data file
    dataset_train = dataset_train.take(200)
    output_data_dir = gen_data_dir
    return output_data_dir,dataset_train 

def optimizer_setting():
    #optimizing settings
    decay_rate = get_map('decay_rate')
    initial_learning_rate = get_map('initial_learning_rate')
    decay_steps = get_map('decay_step')
    exponential_decay = keras.optimizers.schedules.ExponentialDecay(initial_learning_rate, decay_steps, decay_rate,staircase=True)
    return exponential_decay

def log_setting(restore_info,checkpoint):
    n_iteration = get_map('num_iterations')
    decoder_type = get_map('selected_decoder_type')
    (ckpts_dir,ckpt_nm,_,_) = restore_info
    # summary recorder
    summary_writer = tf.summary.create_file_writer('./tensorboard/'+str(decoder_type)+'/'+str(n_iteration)+'th'+'/')     # the parameter is the log folder we created
    # tf.summary.trace_on(graph=True, profiler=True)  # Open Trace option, then the dataflow graph and profiling information can be recorded
    #sparse_categorical_accuracy = tf.keras.metrics.SparseCategoricalAccuracy()
    manager_current = tf.train.CheckpointManager(checkpoint, directory=ckpts_dir, checkpoint_name=ckpt_nm, max_to_keep=5)
    logger_info = (summary_writer,manager_current)
    return logger_info