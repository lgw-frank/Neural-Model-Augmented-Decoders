# Neural-Model-Augmented Hybrid NMS-OSD Decoders for Near-ML Performance in Short Block Codes

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b.svg)](https://arxiv.org/abs/2509.25580)

A practical implementation achieving optimal trade-offs among **FER performance**, **high throughput**, **low latency**, and **moderate complexity** for short block code decoding.

> **📝 Implementation Notice**
>
> This project is released under the **MIT License**. However, please note that specific algorithmic implementations within the codebase are protected by Chinese Patents:
> - **ZL 2024 1 1666758.9**
> - **ZL 2025 1 0795632.X**
>
> The open-source license **does not grant** rights for commercial use of these patented technologies. Separate commercial licensing is required.
>
> 本项目基于 **MIT 许可证**开源。请注意，代码中的特定算法实现受中国专利保护：
> - **ZL 2024 1 1666758.9**
> - **ZL 2025 1 0795632.X**
>
> 开源许可证**未授予**这些专利技术的商业使用权。商业用途需要单独授权。

**For details, please see:** [`LICENSE`](LICENSE) and [`PATENTS`](PATENTS)  
**详情请参阅：** [`LICENSE`](LICENSE.zh-CN) 和 [`PATENTS`](PATENTS.zh-CN) 文件

---

## 🚀 Implementation Status

**Source code will be released within one week**, following comprehensive documentation and code cleanup.

Associated research paper:  
**"Neural-Model-Augmented Hybrid NMS-OSD Decoders for Near-ML Performance in Short Block Codes"**  
*arXiv preprint available at: [arXiv:2509.25580](https://arxiv.org/abs/2509.25580)*

---

## 📁 Project Structure
├── LDPC_codes/ # 🎯 LDPC code implementations (training & inference)
├── BCH_codes/ # 📊 BCH code implementations (training & inference)
├── RS_codes/ # 🧠 Reed-Solomon code implementations (training & inference)
├── utilities/ # 🔧 Utility functions (visualization, analysis)
├── LICENSE # 📄 MIT License
├── PATENTS # ⚖️ Patent disclosure (English)
├── PATENTS.zh-CN # ⚖️ 专利声明 (中文)
└── README.md # 📖 Project documentation

---
## 🔍 Suggested Roadmap

Strongly recommend to read the `Readme.md` file in each package to get an overview of the main functionality, inputs, and outputs.

### 📚 LDPC Code Implementation Workflow (Similarly for other codes of varied block lengths)
All related packages are located in `./LDPC_codes/LDPC128_64/`
#### ⚡ Training Stage

1. **Training Data Generation** (`Training_data_gen_128`)
   - Generate training datasets for model development

2. **NMS Model Training** (`LDPC_128_training`) 
   - Train NMS (Normalized Min-Sum) model
   - Obtain training samples for DIA model

3. **DIA Model Training** (`DL_Training` with `ALMLT=False`)
   - Train DIA model with ALMLT option disabled
   - Prepare for decoding path optimization

4. **Decoding Path Optimization** (`Optimizing_decoding_path`)
   - Optimize and secure decoding path based on bit reliability estimates from DIA model
   - Establish effective decoding path

5. **SWA Model Training** (`DL_Training` with `ALMLT=True`)
   - Train SWA model with ALMLT option enabled
   - Finalize model training phase

#### 🧪 Testing Stage

1. **Testing Data Generation** (`Testing_data_gen_128`)
   - Generate comprehensive testing datasets across SNR points

2. **NMS Performance Evaluation** (`LDPC_128_testing`)
   - Record Frame Error Rate (FER) metrics per SNR
   - Obtain NMS decoding failure files for each SNR point

3. **Advanced Decoding** (`DL_Testing`)
   - Utilize trained DIA and SWA models to decode NMS failures
   - Process saved failure files across all SNR points

#### 📊 Validation & Analysis Stage

- **`Original_OSD_Testing` Package**
  - Validates divergence of mean reliability from ALMLT calculations by generating
   curves for real NMS decoding failures.
  - **Output**: Figure 5 (page 6) in the paper

- **`Testing_decoding_path` Package**
  - Validates effectiveness of optimized decoding paths from `Optimizing_decoding_path` by
  assessing decoding path optimization results
  - **Output**: Figure 6 (page 6) in the paper

## 🎯 Key Features

- **Near-ML Performance**: Approaches maximum likelihood decoding for short block codes
- **Hybrid Architecture**: Combines Neural Min-Sum (NMS) and Ordered Statistics Decoding (OSD)
- **Practical Efficiency**: Optimized for throughput-latency-complexity trade-offs
- **Multi-Code Support**: Implementations for LDPC, BCH, and Reed-Solomon codes

---

## 📜 License

This project is open-sourced under the **MIT License**. See the [LICENSE](LICENSE) file for details.

**Important**: Commercial use of the patented technologies requires additional licensing.