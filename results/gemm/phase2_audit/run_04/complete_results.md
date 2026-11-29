# Independent audit: all measured results

Source: `results/gemm/phase2_audit/run_04`. Five fresh-process sessions; 10 warm-ups and 30 timed rounds per mode/shape.
Measurement block order varies across sessions; resident outputs are reused within each block.
Values below retain every validation failure; TF32 is a different-precision diagnostic control.
Errors compare complete GPU outputs with the independently configured pedantic anchor. CPU scopes are explicit in raw CSV.

## Session 1

### 4096 x 4096 x 4096

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 145.939842 | 15.289307 | 129.176743 | 168.173157 | 0.9418 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| bank128_k32 | 18.292463 | 0.873729 | 17.030497 | 19.278175 | 7.5134 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_pedantic | 13.204144 | 0.764088 | 11.845184 | 14.056736 | 10.4088 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 12.066080 | 0.583032 | 11.471264 | 13.843392 | 11.3905 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 15.614000 | 3.579496 | 12.521568 | 20.804096 | 8.8023 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 6.808720 | 0.415120 | 6.387328 | 7.183168 | 20.1857 | 3.002548e-02 | 2.611221e-04 | FAIL | FAIL |

### 1024 x 1024 x 1024

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 1.431280 | 0.038592 | 1.401440 | 1.481536 | 1.5004 | 8.010864e-05 | 5.988624e-07 | PASS | PASS |
| bank128_k32 | 0.262752 | 0.000472 | 0.260704 | 0.273280 | 8.1730 | 8.010864e-05 | 5.988624e-07 | PASS | PASS |
| cublas_pedantic | 0.164672 | 0.003536 | 0.161376 | 0.171104 | 13.0410 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 0.138240 | 0.003056 | 0.134880 | 0.151424 | 15.5345 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 0.147584 | 0.016232 | 0.136672 | 0.160576 | 14.5509 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 0.098944 | 0.000432 | 0.097088 | 0.101216 | 21.7040 | 1.343417e-02 | 2.612871e-04 | PASS | FAIL |

### 2048 x 2048 x 2048

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 13.161856 | 2.269792 | 11.923680 | 16.283840 | 1.3053 | 1.716614e-04 | 8.244713e-07 | PASS | PASS |
| bank128_k32 | 2.318240 | 0.564032 | 1.997344 | 2.852800 | 7.4107 | 1.716614e-04 | 8.244713e-07 | PASS | PASS |
| cublas_pedantic | 2.636400 | 0.542120 | 1.704064 | 3.974112 | 6.5164 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 1.118192 | 0.428568 | 1.111232 | 1.550560 | 15.3640 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 1.517440 | 0.026880 | 1.508704 | 1.545600 | 11.3216 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 1.006080 | 0.133304 | 0.872768 | 1.035584 | 17.0760 | 2.097893e-02 | 2.608548e-04 | PASS | FAIL |

### 513 x 769 x 257

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 0.108320 | 0.000192 | 0.108064 | 0.110560 | 1.8720 | 1.907349e-05 | 2.734086e-07 | PASS | PASS |
| bank128_k32 | 0.038672 | 0.000160 | 0.038464 | 0.043552 | 5.2434 | 1.907349e-05 | 2.734086e-07 | PASS | PASS |
| cublas_pedantic | 0.025488 | 0.002056 | 0.022624 | 0.032704 | 7.9556 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 0.025904 | 0.001984 | 0.023232 | 0.033728 | 7.8278 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 0.025552 | 0.002256 | 0.023936 | 0.032544 | 7.9356 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 0.019392 | 0.001984 | 0.018848 | 0.023520 | 10.4564 | 6.755590e-03 | 2.618958e-04 | PASS | FAIL |

## Session 2

### 4096 x 4096 x 4096

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 143.496437 | 10.140270 | 134.870758 | 160.540771 | 0.9578 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| bank128_k32 | 18.775072 | 3.967175 | 15.118656 | 27.406977 | 7.3203 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_pedantic | 12.465968 | 0.694376 | 11.291040 | 14.296832 | 11.0251 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 12.183552 | 0.666712 | 11.114208 | 13.204160 | 11.2807 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 15.270720 | 2.909920 | 12.406752 | 18.003168 | 9.0002 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 6.371824 | 0.557112 | 6.120768 | 7.358752 | 21.5698 | 2.934265e-02 | 2.612591e-04 | FAIL | FAIL |

### 1024 x 1024 x 1024

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 1.481168 | 0.089968 | 1.427488 | 1.638688 | 1.4499 | 7.629395e-05 | 5.974202e-07 | PASS | PASS |
| bank128_k32 | 0.222976 | 0.000224 | 0.222816 | 0.223712 | 9.6310 | 7.629395e-05 | 5.974202e-07 | PASS | PASS |
| cublas_pedantic | 0.160336 | 0.003456 | 0.156608 | 0.166752 | 13.3936 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 0.145216 | 0.004032 | 0.141152 | 0.162848 | 14.7882 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 0.160704 | 0.003000 | 0.156160 | 0.166912 | 13.3630 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 0.090448 | 0.002656 | 0.081760 | 0.099136 | 23.7427 | 1.343966e-02 | 2.609342e-04 | PASS | FAIL |

### 2048 x 2048 x 2048

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 14.365712 | 2.535480 | 11.563072 | 16.822016 | 1.1959 | 1.602173e-04 | 8.250208e-07 | PASS | PASS |
| bank128_k32 | 1.692064 | 0.022888 | 1.557216 | 1.710432 | 10.1532 | 1.602173e-04 | 8.250208e-07 | PASS | PASS |
| cublas_pedantic | 1.540944 | 0.019032 | 1.521728 | 1.544256 | 11.1489 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 1.444272 | 0.074024 | 1.251552 | 1.517792 | 11.8952 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 1.541792 | 0.020408 | 1.519776 | 1.545536 | 11.1428 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 0.719360 | 0.129776 | 0.589952 | 0.728192 | 23.8822 | 2.101135e-02 | 2.608752e-04 | PASS | FAIL |

### 513 x 769 x 257

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 0.108320 | 0.000160 | 0.108160 | 0.110336 | 1.8720 | 1.716614e-05 | 2.722656e-07 | PASS | PASS |
| bank128_k32 | 0.038656 | 0.000216 | 0.038560 | 0.039328 | 5.2455 | 1.716614e-05 | 2.722656e-07 | PASS | PASS |
| cublas_pedantic | 0.025536 | 0.002656 | 0.024000 | 0.246432 | 7.9406 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 0.025312 | 0.001024 | 0.023072 | 0.031808 | 8.0109 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 0.027568 | 0.002072 | 0.024032 | 0.028256 | 7.3553 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 0.020304 | 0.003704 | 0.018624 | 0.025888 | 9.9868 | 6.588936e-03 | 2.613394e-04 | PASS | FAIL |

## Session 3

### 4096 x 4096 x 4096

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 144.333908 | 8.397938 | 133.511612 | 156.757919 | 0.9522 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| bank128_k32 | 16.708496 | 0.649216 | 15.824032 | 18.834335 | 8.2257 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_pedantic | 14.610128 | 4.411880 | 11.728800 | 19.915071 | 9.4071 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 12.535584 | 0.718000 | 11.595296 | 13.242048 | 10.9639 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 12.123600 | 1.095168 | 10.948896 | 14.288032 | 11.3365 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 8.377936 | 0.619440 | 7.458656 | 8.983712 | 16.4049 | 3.005219e-02 | 2.610609e-04 | FAIL | FAIL |

### 1024 x 1024 x 1024

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 1.448848 | 0.050400 | 1.421888 | 1.509792 | 1.4822 | 6.866455e-05 | 5.979667e-07 | PASS | PASS |
| bank128_k32 | 0.301568 | 0.001432 | 0.233152 | 0.302880 | 7.1211 | 6.866455e-05 | 5.979667e-07 | PASS | PASS |
| cublas_pedantic | 0.151376 | 0.002080 | 0.147648 | 0.153792 | 14.1864 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 0.150288 | 0.003368 | 0.146368 | 0.156224 | 14.2891 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 0.136496 | 0.002032 | 0.134560 | 0.143424 | 15.7329 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 0.093056 | 0.001704 | 0.092800 | 0.097312 | 23.0773 | 1.449013e-02 | 2.614961e-04 | PASS | FAIL |

### 2048 x 2048 x 2048

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 14.110304 | 4.345000 | 11.566784 | 17.119743 | 1.2175 | 1.525879e-04 | 8.251117e-07 | PASS | PASS |
| bank128_k32 | 1.714784 | 0.029752 | 1.672480 | 1.741472 | 10.0187 | 1.525879e-04 | 8.251117e-07 | PASS | PASS |
| cublas_pedantic | 1.470160 | 0.011992 | 1.467456 | 1.483936 | 11.6857 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 1.467280 | 0.005736 | 1.463296 | 1.883232 | 11.7087 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 1.363152 | 0.210136 | 0.926336 | 1.514592 | 12.6030 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 0.960752 | 0.096312 | 0.864480 | 1.057728 | 17.8817 | 2.129745e-02 | 2.611247e-04 | PASS | FAIL |

### 513 x 769 x 257

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 0.112544 | 0.001536 | 0.112192 | 0.115136 | 1.8017 | 2.098083e-05 | 2.721535e-07 | PASS | PASS |
| bank128_k32 | 0.038688 | 0.000160 | 0.038464 | 0.039360 | 5.2412 | 2.098083e-05 | 2.721535e-07 | PASS | PASS |
| cublas_pedantic | 0.024320 | 0.004576 | 0.022816 | 0.031072 | 8.3376 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 0.028032 | 0.004384 | 0.022944 | 0.031680 | 7.2336 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 0.024896 | 0.004056 | 0.022880 | 0.028160 | 8.1447 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 0.019472 | 0.000968 | 0.018880 | 0.025504 | 10.4135 | 6.784320e-03 | 2.618532e-04 | PASS | FAIL |

## Session 4

### 4096 x 4096 x 4096

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 143.403328 | 12.272011 | 131.454529 | 165.530045 | 0.9584 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| bank128_k32 | 15.928944 | 1.467137 | 14.796128 | 19.763329 | 8.6283 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_pedantic | 14.952672 | 2.254104 | 12.808736 | 17.262177 | 9.1916 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 12.098368 | 1.006568 | 11.019936 | 13.548352 | 11.3601 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 12.946048 | 4.010816 | 11.553024 | 19.852415 | 10.6163 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 6.549360 | 0.322760 | 6.223936 | 7.006176 | 20.9851 | 3.151512e-02 | 2.613096e-04 | FAIL | FAIL |

### 1024 x 1024 x 1024

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 1.513968 | 0.150456 | 1.452416 | 1.645760 | 1.4184 | 9.155273e-05 | 5.974569e-07 | PASS | PASS |
| bank128_k32 | 0.230112 | 0.002056 | 0.201920 | 0.242432 | 9.3323 | 9.155273e-05 | 5.974569e-07 | PASS | PASS |
| cublas_pedantic | 0.171280 | 0.024576 | 0.144704 | 0.180640 | 12.5379 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 0.169632 | 0.003360 | 0.164960 | 0.177216 | 12.6597 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 0.148176 | 0.003160 | 0.145088 | 0.152256 | 14.4928 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 0.094224 | 0.002040 | 0.091008 | 0.095904 | 22.7913 | 1.334190e-02 | 2.608200e-04 | PASS | FAIL |

### 2048 x 2048 x 2048

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 14.504736 | 2.094391 | 11.541376 | 16.949440 | 1.1844 | 1.525879e-04 | 8.254353e-07 | PASS | PASS |
| bank128_k32 | 1.665120 | 0.116904 | 1.202400 | 1.775776 | 10.3175 | 1.525879e-04 | 8.254353e-07 | PASS | PASS |
| cublas_pedantic | 1.347216 | 0.191168 | 1.342304 | 1.544096 | 12.7521 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 1.563648 | 0.007872 | 1.553504 | 1.572960 | 10.9870 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 1.492336 | 0.143544 | 1.314240 | 1.564640 | 11.5121 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 1.004064 | 0.053088 | 0.885056 | 1.075392 | 17.1103 | 2.410889e-02 | 2.609190e-04 | PASS | FAIL |

### 513 x 769 x 257

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 0.108464 | 0.000600 | 0.108096 | 0.110272 | 1.8695 | 1.716614e-05 | 2.727087e-07 | PASS | PASS |
| bank128_k32 | 0.039200 | 0.000248 | 0.038496 | 0.043520 | 5.1727 | 1.716614e-05 | 2.727087e-07 | PASS | PASS |
| cublas_pedantic | 0.028384 | 0.005608 | 0.022720 | 0.031488 | 7.1439 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 0.024720 | 0.004424 | 0.023072 | 0.031456 | 8.2027 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 0.028368 | 0.004096 | 0.023328 | 0.030656 | 7.1479 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 0.019248 | 0.000672 | 0.018656 | 0.024224 | 10.5347 | 6.519318e-03 | 2.611116e-04 | PASS | FAIL |

## Session 5

### 4096 x 4096 x 4096

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 141.499245 | 16.366222 | 126.810013 | 180.035522 | 0.9713 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| bank128_k32 | 19.878495 | 5.715087 | 15.177632 | 24.933697 | 6.9140 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_pedantic | 12.560400 | 0.751744 | 11.695776 | 13.685536 | 10.9422 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 11.496032 | 0.546456 | 10.944608 | 12.431360 | 11.9553 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 13.889344 | 0.411480 | 13.018400 | 14.383264 | 9.8953 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 7.192624 | 0.333480 | 6.701536 | 7.434880 | 19.1083 | 2.979851e-02 | 2.612298e-04 | FAIL | FAIL |

### 1024 x 1024 x 1024

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 1.368480 | 0.013664 | 1.354336 | 1.380992 | 1.5692 | 6.866455e-05 | 5.980334e-07 | PASS | PASS |
| bank128_k32 | 0.227168 | 0.001608 | 0.225408 | 0.238528 | 9.4533 | 6.866455e-05 | 5.980334e-07 | PASS | PASS |
| cublas_pedantic | 0.165696 | 0.010584 | 0.160640 | 0.177728 | 12.9604 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 0.142016 | 0.002608 | 0.138592 | 0.151264 | 15.1214 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 0.162912 | 0.003648 | 0.158272 | 0.172032 | 13.1819 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 0.103280 | 0.002208 | 0.101536 | 0.106400 | 20.7928 | 1.428699e-02 | 2.611630e-04 | PASS | FAIL |

### 2048 x 2048 x 2048

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 12.580672 | 2.068592 | 11.376000 | 16.156481 | 1.3656 | 1.831055e-04 | 8.252939e-07 | PASS | PASS |
| bank128_k32 | 1.866160 | 0.145928 | 1.805472 | 2.310400 | 9.2060 | 1.831055e-04 | 8.252939e-07 | PASS | PASS |
| cublas_pedantic | 2.671824 | 0.405336 | 2.376928 | 3.224032 | 6.4300 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 1.248640 | 0.315912 | 0.933696 | 1.567232 | 13.7589 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 1.600928 | 0.001960 | 1.597504 | 3.270784 | 10.7312 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 0.856944 | 0.031272 | 0.854240 | 0.891424 | 20.0478 | 2.139187e-02 | 2.611095e-04 | PASS | FAIL |

### 513 x 769 x 257

| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| naive | 0.110352 | 0.001312 | 0.107584 | 0.113184 | 1.8375 | 1.907349e-05 | 2.729909e-07 | PASS | PASS |
| bank128_k32 | 0.040480 | 0.001256 | 0.039008 | 0.041408 | 5.0092 | 1.907349e-05 | 2.729909e-07 | PASS | PASS |
| cublas_pedantic | 0.026656 | 0.000528 | 0.026016 | 0.027104 | 7.6070 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_fp32_no_tf32 | 0.026768 | 0.000712 | 0.025824 | 0.034464 | 7.5751 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_default | 0.026512 | 0.000656 | 0.025920 | 0.027904 | 7.6483 | 0.000000e+00 | 0.000000e+00 | PASS | PASS |
| cublas_tf32 | 0.021440 | 0.000752 | 0.020544 | 0.022848 | 9.4576 | 6.677091e-03 | 2.618868e-04 | PASS | FAIL |

