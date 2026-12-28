# Software and data availability

- **Name of software:** PG-MTSF
- **Developers:** Ruochen Cao and the PG-MTSF co-authors
- **Contact:** Xinyong Xu (xuxinyong@ncwu.edu.cn)
- **Date first available:** 2026 (submitted version)
- **Software required:** Python 3.9 or later and the packages in `requirements.txt`; a CUDA-capable PyTorch installation is optional.
- **Programming language:** Python
- **Source code:** The reviewed implementation is publicly available at https://github.com/TYUT-Jiaxian/PG-MTSF. The submission also includes `PG-MTSF_Source_Code.zip` as a versioned snapshot.
- **Documentation:** Installation, configuration, calibration, and training instructions are provided in `README.md`.
- **Data availability:** The operational SCADA observations concern critical water-transfer infrastructure and are governed by data-owner confidentiality and security restrictions. They therefore cannot be publicly released. Aggregated results required to evaluate the reported conclusions are included in the article and appendices.
- **Reproducibility without restricted data:** Unit tests use generated tensors and disclose no observations. Station-independent model code, loss definitions, hydraulic equations, the coefficients reported in Appendix B, configuration templates, and the private-data calibration workflow are included.
