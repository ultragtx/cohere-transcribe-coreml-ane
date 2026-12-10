## Apple M4 Pro, macOS 26.7.3, 24 GB

```
nano/encoder_1200.mlpackage: plan {'CPU': 21, 'NeuralEngine': 2895}  CPU+ANE 16.6 ms  CPU only 49.7 ms
nano_q8c/decoder_q16_c128_f150.mlpackage: plan {'CPU': 13, 'NeuralEngine': 463}  CPU+ANE 3.0 ms  CPU only 3.7 ms
nano_q8c/decoder_q1_c128_f150.mlpackage: plan {'CPU': 13, 'NeuralEngine': 463}  CPU+ANE 2.6 ms  CPU only 2.1 ms
2b_s6/encoder_1200_p1of6.mlpackage: plan {'CPU': 19, 'NeuralEngine': 928}  CPU+ANE 11.4 ms  CPU only 31.1 ms
2b_s6_q8c/encoder_1200_p1of6.mlpackage: plan {'CPU': 19, 'NeuralEngine': 928}  CPU+ANE 11.5 ms  CPU only 30.9 ms
2b_s6_q4b32/encoder_1200_p1of6.mlpackage: plan {'CPU': 571, 'NeuralEngine': 376}  CPU+ANE 30.8 ms  CPU only 31.6 ms
2b_s6_p4g16/encoder_1200_p1of6.mlpackage: plan {'CPU': 19, 'NeuralEngine': 928}  CPU+ANE 11.5 ms  CPU only 30.4 ms
2b_s3/encoder_1200_p1of3.mlpackage: plan {'CPU': 19, 'NeuralEngine': 1848}  CPU+ANE 23.2 ms  CPU only 61.8 ms
2b_s3_q8c/encoder_1200_p1of3.mlpackage: plan {'CPU': 19, 'NeuralEngine': 1848}  CPU+ANE 22.7 ms  CPU only 62.6 ms
2b_s1_q8c/encoder_1200_p0of1.mlpackage: plan {'CPU': 21, 'NeuralEngine': 5719}  CPU+ANE 70.6 ms  CPU only 207.4 ms
2b_s1_p4g16/encoder_1200_p0of1.mlpackage: plan {'CPU': 21, 'NeuralEngine': 5719}  CPU+ANE 70.2 ms  CPU only 193.4 ms
2b_dec_q8c/decoder_q16_c128_f150.mlpackage: plan {'CPU': 13, 'NeuralEngine': 911}  CPU+ANE 5.0 ms  CPU only 6.6 ms
2b_dec_q8c/decoder_q1_c128_f150.mlpackage: plan {'CPU': 13, 'NeuralEngine': 911}  CPU+ANE 6.4 ms  CPU only 3.9 ms
2b_dec_q4b32/decoder_q16_c128_f150.mlpackage: plan {'CPU': 924}  CPU+ANE 6.7 ms  CPU only 6.7 ms
2b_dec_q4b32/decoder_q1_c128_f150.mlpackage: plan {'CPU': 924}  CPU+ANE 3.7 ms  CPU only 3.8 ms

chain of 6 (2b_s6_q8c/encoder_1200_p0of6.mlpackage ...): CPU+ANE 72.4 ms  CPU only 195.5 ms
chain of 6 (2b_s6/encoder_1200_p0of6.mlpackage ...): CPU+ANE 71.7 ms  CPU only 198.8 ms

Nano int8 vs transformers:
tokens equal (no guess): True 54 54
encoder 16.9 ms
coreml vs torch: 54/54 tokens equal
refresh with guesses: equal=True calls={'q': 4, 'q1': 3} decode wall=21 ms q16 median=3.0 ms q1 median=2.6 ms
refresh without guesses: 149 ms, q1 median=2.7 ms
```

Package sizes:
```
626M	2b_s6/encoder_1200_p1of6.mlpackage
314M	2b_s6_q8c/encoder_1200_p1of6.mlpackage
177M	2b_s6_q4b32/encoder_1200_p1of6.mlpackage
158M	2b_s6_p4g16/encoder_1200_p1of6.mlpackage
1.2G	2b_s3/encoder_1200_p1of3.mlpackage
628M	2b_s3_q8c/encoder_1200_p1of3.mlpackage
1.9G	2b_s1_q8c/encoder_1200_p0of1.mlpackage
956M	2b_s1_p4g16/encoder_1200_p0of1.mlpackage
```
