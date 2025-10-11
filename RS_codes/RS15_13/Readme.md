# Binary Image of RS (15,13) Decoding Framework Overview

RS (15,13) code is a short high-rate code with limited minimum distance, which necessitates addressing **Undetected Decoding Errors (UDE)**. These occur when the decoded codeword from Normalized Min-Sum (NMS) decoding differs from the transmitted codeword, despite both satisfying all parity-check constraints. To mitigate this challenge, we propose a UDE detection model that prioritizes identifying false positives (UDEs) while accepting the risk of occasional false negatives (rejecting valid cases).

## 🔍 Implementation Roadmap

Unlike longer codes, short high-rate codes like RS (15,13) require **UDE detection after NMS decoding** before proceeding to Ordered Statistics Decoding (OSD). Given the short block length and sufficient performance with lower-order OSD, we omit DIA and SWA models in favor of conventional OSD for its simplicity and computational efficiency.

## 📚 RS (15,13) Code Implementation Workflow  (Similarly for other short high-rate codes)

All related packages are located in `./RS_codes/RS15_13/`

### ⚡ Training Stage

1. **Training Data Generation** (`Training_data_gen_60`)
   - Generate comprehensive training datasets for model development and validation

2. **NMS Model Training** (`RS_60_training_UDE`)
   - Train Normalized Min-Sum (NMS) model with `acquire_undetected_samples = True` to collect training samples for UDE detection
   - Apply both NMS and UDE models to obtain performance metrics

### 🧪 Testing Stage

1. **Testing Data Generation** (`Testing_data_gen_60`)
   - Generate comprehensive testing datasets across multiple SNR points

2. **NMS Performance Evaluation** (`RS_60_testing_UDE`)
   - Record Frame Error Rate (FER) metrics for each SNR point
   - Generate NMS decoding failure files after applying both NMS and UDE models

3. **Post-processing** (`Original_OSD_Testing`)
   - Process saved failure files across all SNR points using conventional OSD
   - Output FER comparisons between:
     - OSD alone
     - OSD component within the hybrid NMS-OSD framework
   - Calculate mean delta metric measuring divergence between ALMLT estimates and actual measurements