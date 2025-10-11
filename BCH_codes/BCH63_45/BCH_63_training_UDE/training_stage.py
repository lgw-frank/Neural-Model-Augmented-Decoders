# -*- coding: utf-8 -*-
"""
Created on Tue Aug 30 21:29:58 2022

@author: lgw
"""
import numpy as np
np.set_printoptions(precision=3)
#import matplotlib
import tensorflow  as tf
import globalmap as GL
import ms_decoder_dense as Decoder_module
#import ms_decoder_dense_convention as Decoder_module
from typing import Any, Dict,Optional, Union
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2_as_graph


def try_count_flops(model: Union[tf.Module, tf.keras.Model],
                    inputs_kwargs: Optional[Dict[str, Any]] = None,
                    output_path: Optional[str] = None):
    """Counts and returns model FLOPs.
  Args:
    model: A model instance.
    inputs_kwargs: An optional dictionary of argument pairs specifying inputs'
      shape specifications to getting corresponding concrete function.
    output_path: A file path to write the profiling results to.
  Returns:
    The model's FLOPs.
  """
    if hasattr(model, 'inputs'):
        try:
            # Get input shape and set batch size to 1.
            if model.inputs:
                inputs = [
                    tf.TensorSpec([1] + input.shape[1:], input.dtype)
                    for input in model.inputs
                ]
                concrete_func = tf.function(model).get_concrete_function(inputs)
            # If model.inputs is invalid, try to use the input to get concrete
            # function for model.call (subclass model).
            else:
                concrete_func = tf.function(model.call).get_concrete_function(
                    **inputs_kwargs)
            frozen_func, _ = convert_variables_to_constants_v2_as_graph(concrete_func)

            # Calculate FLOPs.
            run_meta = tf.compat.v1.RunMetadata()
            opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
            if output_path is not None:
                opts['output'] = f'file:outfile={output_path}'
            else:
                opts['output'] = 'none'
            flops = tf.compat.v1.profiler.profile(
                graph=frozen_func.graph, run_meta=run_meta, options=opts)
            return flops.total_float_ops
        except Exception as e:  # pylint: disable=broad-except
            print('Failed to count model FLOPs with error %s, because the build() '
                 'methods in keras layers were not called. This is probably because '
                 'the model was not feed any input, e.g., the max train step already '
                 'reached before this run.', e)
            return None
    return None
def print_flops(model):
    flops = try_count_flops(model)
    print(flops/1e3,"K Flops")

    
def train_undetected_error(restore_info):
    prefix_str = GL.get_map('prefix_str')
    unit_batch_size = GL.get_map('unit_batch_size')
    code = GL.get_map('code_parameters')
    if GL.get_map('ALL_ZEROS_CODEWORD_TRAINING'):
        input_file_name = f'{prefix_str}-train-allzero-parity-pass.tfrecord'
    else:
        input_file_name = f'{prefix_str}-train-nonzero-parity-pass.tfrecord'      
        
    _,iterator = GL.data_setting(code,unit_batch_size,input_file_name,'one',suffix_dir=True)

    exponential_decay = GL.optimizer_setting()
    #instance of Model creation   
    UDE_model = Decoder_module.conv_undetected()
    # Explicitly build the model with dummy input
    dummy_input_shape = (None, GL.get_map('num_iterations'),1)  # Replace with actual shape
    UDE_model.build(dummy_input_shape)  # ⚠️ This triggers build() in Decoder_Layer
    print("Pre-restoration weight:")
    UDE_model.print_model_weights_clean()
    
    optimizer =  tf.keras.optimizers.Adam(exponential_decay)
   
    # save restoring info
    checkpoint = tf.train.Checkpoint(myAwesomeModel=UDE_model, myAwesomeOptimizer=optimizer)
    logger_info = GL.log_setting(restore_info,checkpoint)
    start_step = 0
    #unpack related info for restoraging
    [ckpts_dir,ckpt_nm,ckpts_dir_par,restore_step] = restore_info  
    if restore_step:
        start_step,ckpt_f = Decoder_module.retore_saved_model(ckpts_dir,restore_step,ckpt_nm)
        status = checkpoint.restore(ckpt_f)
        print("Post-restoration weight:")
        UDE_model.print_model_weights_clean()
        #status.assert_existing_objects_matched()  
        status.expect_partial()
    UDE_model = Decoder_module.training_undetected_block(start_step,UDE_model,optimizer,\
                exponential_decay,iterator,logger_info,restore_info)
    return UDE_model


def training_stage(restore_info):
    unit_batch_size = GL.get_map('unit_batch_size')
    code = GL.get_map('code_parameters')
    train_iterator = GL.build_training_dataset(code,unit_batch_size)
    exponential_decay = GL.optimizer_setting()
    NMS_model = Decoder_module.Decoding_model()
    # Explicitly build the model with dummy input
    dummy_input_shape = (None, code.n)  # Replace with actual shape
    NMS_model.build(dummy_input_shape)  # ⚠️ This triggers build() in Decoder_Layer
    print("Pre-restoration weight:", NMS_model.decoder_layer.decoder_check_normalizor.numpy())
    optimizer =  tf.keras.optimizers.Adam(exponential_decay) 
    # save restoring info
    checkpoint = tf.train.Checkpoint(myAwesomeModel=NMS_model, myAwesomeOptimizer=optimizer)
    logger_info = GL.log_setting(restore_info,checkpoint)
    #unpack related info for restoraging
    start_step = 0
    #unpack related info for restoraging
    [ckpts_dir,ckpt_nm,ckpts_dir_par,restore_step] = restore_info  
    if restore_step:
        start_step,ckpt_f = Decoder_module.retore_saved_model(ckpts_dir,restore_step,ckpt_nm)
        status = checkpoint.restore(ckpt_f)
        print("Post-restoration weight:", NMS_model.decoder_layer.decoder_check_normalizor.numpy())
        #status.assert_existing_objects_matched()  
        status.expect_partial()
    if GL.get_map('loss_process_indicator'):
        NMS_model = Decoder_module.training_block(start_step,NMS_model,optimizer,\
                    exponential_decay,train_iterator,logger_info,restore_info)
    return NMS_model

def post_process_input(Model):
    prefix_str = GL.get_map('prefix_str')
    unit_batch_size = GL.get_map('unit_batch_size')
    code = GL.get_map('code_parameters')
    if GL.get_map('ALL_ZEROS_CODEWORD_TRAINING'):
        input_file_name = f'{prefix_str}-train-allzero.tfrecord'
        output_file_name = f'{prefix_str}-train-allzero-parity-pass.tfrecord'
    else:
        input_file_name = f'{prefix_str}-train-nonzero.tfrecord'
        output_file_name = f'{prefix_str}-train-nonzero-parity-pass.tfrecord'   
    output_data_dir,iterator = GL.data_setting(code,unit_batch_size,input_file_name)
    # Define the file path
    retrain_file_dir = output_data_dir+output_file_name
    print('\n')
    #save training samples which pass parity-checks of related code
    feature_inputs,data_labels = Decoder_module.generate_parity_pass_samples(Model,iterator)       
    # Save the data
    Decoder_module.save_decoded_data(feature_inputs,data_labels,retrain_file_dir)  
    #Decoder_module.save_balanced_decoded_data(feature_inputs,data_labels,retrain_file_dir)  
    #print(f'FER:{average_FER:.4f} BER:{average_BER:.4f} Batches:{num_batch}')   
    print("Collecting undetected decoding samples is finished!")
    
def post_process4dia_samples(NMS_model, UDE_model):
    prefix_str = GL.get_map('prefix_str')
    unit_batch_size = GL.get_map('unit_batch_size')
    code = GL.get_map('code_parameters')
    if GL.get_map('ALL_ZEROS_CODEWORD_TRAINING'):
        input_file_name = f'{prefix_str}-train-allzero.tfrecord'
        output_file_name = f'{prefix_str}-retrain-allzero.tfrecord'
    else:
        input_file_name = f'{prefix_str}-train-nonzero.tfrecord'
        output_file_name = f'{prefix_str}-retrain-nonzero.tfrecord'
    data_dir,iterator = GL.data_setting(code,unit_batch_size,input_file_name)
    # Define the file path
    retrain_file_dir = data_dir+output_file_name
    print('\n')
    #save trajectories of NMS failed cases
    buffer_list_data,buffer_list_label,average_FER,average_BER,fals_p_rate,num_samples = Decoder_module.postprocess_training(NMS_model, UDE_model,iterator)
    #save training samples which pass parity-checks of related code
    Decoder_module.save_decoded_data(buffer_list_data,buffer_list_label,retrain_file_dir)  
    #Decoder_module.save_balanced_decoded_data(buffer_list_data,buffer_list_label,retrain_file_dir)  
    print(f'FER:{average_FER:.4f} BER:{average_BER:.4f} False_positive-rate:{fals_p_rate} Num_samples:{num_samples}')   
    print("Collecting targeted cases of decoding is finished!")

