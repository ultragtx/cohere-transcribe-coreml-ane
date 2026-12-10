## Apple M1 Max, macOS 27.2.1, 32 GB

```
nano/encoder_1200.mlpackage: plan {'CPU': 22, 'NeuralEngine': 2894}  CPU+ANE 27.9 ms  CPU only 120.2 ms
nano_q8c/decoder_q16_c128_f150.mlpackage: plan {'CPU': 16, 'NeuralEngine': 460}  CPU+ANE 4.6 ms  CPU only 5.6 ms
nano_q8c/decoder_q1_c128_f150.mlpackage: plan {'CPU': 16, 'NeuralEngine': 460}  CPU+ANE 4.0 ms  CPU only 5.0 ms
2b_s6/encoder_1200_p1of6.mlpackage: plan {'CPU': 19, 'NeuralEngine': 928}  CPU+ANE 19.0 ms  CPU only 48.1 ms
2b_s6_q8c/encoder_1200_p1of6.mlpackage: plan {'CPU': 19, 'NeuralEngine': 928}  CPU+ANE 18.7 ms  CPU only 53.0 ms
2b_s6_q4b32/encoder_1200_p1of6.mlpackage: plan {'CPU': 571, 'NeuralEngine': 376}  CPU+ANE 61.6 ms  CPU only 49.2 ms
2b_s6_p4g16/encoder_1200_p1of6.mlpackage: plan {'CPU': 19, 'NeuralEngine': 928}  CPU+ANE 19.4 ms  CPU only 47.5 ms
2b_s3/encoder_1200_p1of3.mlpackage: plan {'CPU': 1867}  CPU+ANE 108.4 ms  CPU only 98.5 ms
2b_s3_q8c/encoder_1200_p1of3.mlpackage: plan {'CPU': 19, 'NeuralEngine': 1848}  CPU+ANE 36.1 ms  CPU only 95.4 ms
2b_s1_q8c/encoder_1200_p0of1.mlpackage: plan {'CPU': 5740}  CPU+ANE 306.9 ms  CPU only 311.2 ms
2b_s1_p4g16/encoder_1200_p0of1.mlpackage: plan {'CPU': 22, 'NeuralEngine': 5718}  CPU+ANE 115.9 ms  CPU only 359.2 ms
2b_dec_q8c/decoder_q16_c128_f150.mlpackage: plan {'CPU': 16, 'NeuralEngine': 908}  CPU+ANE 8.7 ms  CPU only 10.5 ms
2b_dec_q8c/decoder_q1_c128_f150.mlpackage: plan {'CPU': 16, 'NeuralEngine': 908}  CPU+ANE 7.4 ms  CPU only 9.3 ms
2b_dec_q4b32/decoder_q16_c128_f150.mlpackage: plan {'CPU': 924}  CPU+ANE 10.9 ms  CPU only 10.2 ms
2b_dec_q4b32/decoder_q1_c128_f150.mlpackage: plan {'CPU': 924}  CPU+ANE 9.2 ms  CPU only 9.2 ms

chain of 6 (2b_s6_q8c/encoder_1200_p0of6.mlpackage ...): CPU+ANE 118.2 ms  CPU only 310.8 ms
chain of 6 (2b_s6/encoder_1200_p0of6.mlpackage ...): CPU+ANE 1319.5 ms  CPU only 310.1 ms

Nano int8 vs transformers:
tokens equal (no guess): True 54 54
encoder 28.0 ms
coreml vs torch: 54/54 tokens equal
refresh with guesses: equal=True calls={'q': 4, 'q1': 3} decode wall=36 ms q16 median=5.4 ms q1 median=4.7 ms
refresh without guesses: 274 ms, q1 median=4.8 ms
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
