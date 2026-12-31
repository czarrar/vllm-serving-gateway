# Gemma 4 E2B answer quality (LongBench qa_f1, x100), vs fast-prefill

| Set | Task | Arm | n | F1 | Δ vs ref | 95% CI | Same answer as ref |
|---|---|---|---:|---:|---:|---|---:|
| long | 2wikimqa | fast-prefill | 67 | 34.03 |  |  |  |
| long | 2wikimqa | mobile+fast-prefill | 67 | 26.94 | -7.09 | [-12.94, -2.36] | 45 of 67 |
| long | 2wikimqa | mobile+fi-cap64-nofis | 67 | 29.43 | -4.60 | [-11.48, +1.62] | 44 of 67 |
| long | 2wikimqa | w4a16+fast-prefill | 67 | 37.26 | +3.23 | [-3.40, +10.86] | 47 of 67 |
| long | hotpotqa | fast-prefill | 175 | 36.61 |  |  |  |
| long | hotpotqa | mobile+fast-prefill | 175 | 35.11 | -1.49 | [-5.52, +2.58] | 103 of 175 |
| long | hotpotqa | mobile+fi-cap64-nofis | 175 | 33.48 | -3.13 | [-7.26, +0.91] | 107 of 175 |
| long | hotpotqa | w4a16+fast-prefill | 175 | 33.00 | -3.60 | [-7.72, +0.24] | 122 of 175 |
| long | musique | fast-prefill | 198 | 23.51 |  |  |  |
| long | musique | mobile+fast-prefill | 198 | 19.84 | -3.67 | [-7.39, -0.16] | 87 of 198 |
| long | musique | mobile+fi-cap64-nofis | 198 | 20.67 | -2.84 | [-6.93, +1.07] | 86 of 198 |
| long | musique | w4a16+fast-prefill | 198 | 20.07 | -3.43 | [-7.28, +0.42] | 109 of 198 |
| long | all | fast-prefill | 440 | 30.32 |  |  |  |
| long | all | mobile+fast-prefill | 440 | 27.00 | -3.33 | [-5.77, -0.72] | 235 of 440 |
| long | all | mobile+fi-cap64-nofis | 440 | 27.10 | -3.22 | [-5.87, -0.53] | 237 of 440 |
| long | all | w4a16+fast-prefill | 440 | 27.83 | -2.49 | [-5.00, +0.09] | 278 of 440 |
| short | 2wikimqa | fast-prefill | 200 | 21.12 |  |  |  |
| short | 2wikimqa | mobile+fast-prefill | 200 | 21.17 | +0.04 | [-2.44, +2.38] | 113 of 200 |
| short | 2wikimqa | mobile+fi-cap64-nofis | 200 | 20.60 | -0.52 | [-3.22, +1.97] | 110 of 200 |
| short | 2wikimqa | w4a16+fast-prefill | 200 | 20.72 | -0.41 | [-3.46, +2.52] | 129 of 200 |
| short | hotpotqa | fast-prefill | 200 | 22.54 |  |  |  |
| short | hotpotqa | mobile+fast-prefill | 200 | 21.23 | -1.31 | [-3.84, +1.02] | 122 of 200 |
| short | hotpotqa | mobile+fi-cap64-nofis | 200 | 22.35 | -0.20 | [-2.51, +2.02] | 120 of 200 |
| short | hotpotqa | w4a16+fast-prefill | 200 | 22.17 | -0.37 | [-3.24, +2.33] | 134 of 200 |
| short | musique | fast-prefill | 200 | 9.32 |  |  |  |
| short | musique | mobile+fast-prefill | 200 | 9.08 | -0.24 | [-1.85, +1.42] | 91 of 200 |
| short | musique | mobile+fi-cap64-nofis | 200 | 9.68 | +0.36 | [-1.86, +2.61] | 87 of 200 |
| short | musique | w4a16+fast-prefill | 200 | 8.57 | -0.75 | [-2.55, +0.51] | 104 of 200 |
| short | all | fast-prefill | 600 | 17.66 |  |  |  |
| short | all | mobile+fast-prefill | 600 | 17.16 | -0.50 | [-1.74, +0.72] | 326 of 600 |
| short | all | mobile+fi-cap64-nofis | 600 | 17.54 | -0.12 | [-1.51, +1.24] | 317 of 600 |
| short | all | w4a16+fast-prefill | 600 | 17.15 | -0.51 | [-1.96, +0.94] | 367 of 600 |
