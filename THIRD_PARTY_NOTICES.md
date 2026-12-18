# Third-party code

`src/ru_kws/models/bcresnet.py` and `subspectralnorm.py` originate from
[Qualcomm-AI-research/bcresnet](https://github.com/Qualcomm-AI-research/bcresnet),
commit `656f947a2a757ab5f36f649ed303ea0191cf553e`.

Copyright (c) 2023 Qualcomm Technologies, Inc.
The full BSD-3-Clause-Clear license is retained in
`src/ru_kws/models/QUALCOMM_LICENSE.txt` and included in the Python distribution.
Adaptations include the package-relative import of `SubSpectralNorm`, optional
attention layers and a shared encoder for single-scale and multi-scale classifiers.

No project-wide license for newly authored code has been selected yet.
