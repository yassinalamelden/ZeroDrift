# Frozen detector drift

Validation logit 1.4937679. Baseline FPR 0.012200 (244/20000). Shock FPR 0.062520 (1563/25000).
Unchanged after TPR at 1% FPR 0.712040.
Maximum absolute post-clipping training mean 0.024927851 over 2568 columns. Neutralization uses measured scaled means.

## Highest lift per field

Minimum support: 20 of 1563 false positives.

Field | Value | FP count/share | Reference count/share | Lift
---|---|---:|---:|---:
import_dll | mscoree.dll | 1302/0.8330 | 4303/0.8606 | 0.968
section_name | .sdata | 48/0.0307 | 36/0.0072 | 4.265
signed | no | 1202/0.7690 | 3166/0.6332 | 1.215
machine | IMAGE_FILE_MACHINE_AMD64 | 251/0.1606 | 583/0.1166 | 1.377
subsystem | IMAGE_SUBSYSTEM_WINDOWS_GUI | 1286/0.8228 | 211/0.0422 | 19.497
linker_version | 80.0 | 151/0.0966 | 64/0.0128 | 7.548
size_bucket | 2^24 | 31/0.0198 | 15/0.0030 | 6.611
av_detections | 1 | 53/0.0339 | 1/0.0002 | 169.546
caps_namespace | persistence | 92/0.0589 | 29/0.0058 | 10.148
import_function | mscoree.dll!_CorExeMain | 1215/0.7774 | 194/0.0388 | 20.035

No file_property value reached the minimum support. file_property is non-empty in 0.0% of false positives and 0.0% of reference files; it is empty in every clean reference file.

## Group rankings (domain AUC 0.92067)

- psi_clean: authenticode 0.1075, histogram 0.0369, header 0.0358, general 0.0347, byteentropy 0.0259, strings 0.0254, datadirectories 0.0217, section 0.0067, pefilewarnings 0.0016, imports 0.0010, richheader 0.0001, exports 0.0000
- psi_malware: header 0.0554, authenticode 0.0395, general 0.0368, histogram 0.0332, strings 0.0284, byteentropy 0.0283, datadirectories 0.0238, section 0.0046, pefilewarnings 0.0009, imports 0.0002, richheader 0.0000, exports 0.0000
- domain_gain: authenticode 0.4549, header 0.2279, strings 0.1113, histogram 0.1077, byteentropy 0.0380, section 0.0294, imports 0.0174, datadirectories 0.0130, general 0.0004, pefilewarnings 0.0000, exports 0.0000, richheader 0.0000
- shap_fp_minus_ref: header 10.7126, strings 2.7556, histogram 1.4176, imports 1.3799, section 0.7983, byteentropy 0.1069, datadirectories 0.0593, authenticode 0.0478, pefilewarnings 0.0351, general 0.0034, exports 0.0001, richheader 0.0000

Stage A winner imports ranks in steps 2–4: psi_clean 10, domain_gain 7, shap_fp_minus_ref 4.
0 of 3 descriptive rankings agree with the intervention under the top-three criterion for imports.

## Stage A

Group | FPR | TPR at 1% FPR | TPR at fixed threshold | Fraction removed | TPR drop
---|---:|---:|---:|---:|---:
imports | 0.05492 | 0.74432 | 0.95216 | 0.15103 | -0.03228
header | 0.05908 | 0.66492 | 0.93080 | 0.06836 | 0.04712
byteentropy | 0.06244 | 0.65076 | 0.93608 | 0.00159 | 0.06128
exports | 0.06248 | 0.71184 | 0.95400 | 0.00079 | 0.00020
richheader | 0.06252 | 0.71024 | 0.95412 | 0.00000 | 0.00180
general | 0.06292 | 0.70848 | 0.95344 | -0.00795 | 0.00356
histogram | 0.06376 | 0.61692 | 0.93804 | -0.02464 | 0.09512
pefilewarnings | 0.06452 | 0.70752 | 0.95740 | -0.03975 | 0.00452
section | 0.06580 | 0.64100 | 0.94768 | -0.06518 | 0.07104
authenticode | 0.06808 | 0.70980 | 0.95232 | -0.11049 | 0.00224
datadirectories | 0.07716 | 0.63008 | 0.95232 | -0.29094 | 0.08196
strings | 0.07908 | 0.54152 | 0.90480 | -0.32909 | 0.17052

Stage A selected imports from 12 groups on the same weeks used for evaluation, so its estimated fraction removed is optimistic.

## Stage B within imports

Requested k [5, 20, 50]. Eligible columns 243. Effective k [5, 20, 50]. Controls per k 20.

Empirical p = (1 + controls matching or exceeding the top fraction) / (1 + controls).

k | FPR | TPR at 1% FPR | TPR at fixed threshold | Fraction removed | Control p95 | TPR drop | Controls beaten | Empirical p
---:|---:|---:|---:|---:|---:|---:|---:|---:
5 | 0.05476 | 0.73752 | 0.95208 | 0.15421 | 0.09857 | -0.02548 | 20/20 | 0.04762
20 | 0.05484 | 0.74072 | 0.95204 | 0.15262 | 0.06987 | -0.02868 | 20/20 | 0.04762
50 | 0.05476 | 0.73900 | 0.95200 | 0.15421 | 0.10894 | -0.02696 | 20/20 | 0.04762

Highest-PSI column indices in order: [1612, 2263, 994, 995, 1028, 1304, 1891, 1113, 1532, 2048, 2026, 2047, 1864, 1970, 1848, 2237, 2253, 1039, 1265, 1703, 1440, 2121, 1343, 1478, 1567, 2113, 1026, 1534, 1983, 1285, 1547, 1690, 1742, 1873, 1950, 1964, 2054, 2082, 2147, 2241, 1294, 1875, 1000, 1258, 1270, 1388, 1562, 1563, 1640, 1710].

Top five columns in imports (global index → zero-based group offset): 1612 → 618, 2263 → 1269, 994 → 0, 995 → 1, 1028 → 34.
In thrember ImportsInfo, offsets 0 and 1 count imported functions and distinct DLLs, 2–257 count hashed DLL names, and 258–1281 count hashed DLL-qualified function names.

In-sample partial cause at k=5: neutralizing 5 imports columns removes 15.4% of the FPR jump; it beats 20/20 random controls (empirical p = 1/21 ≈ 0.048, the smallest 20 controls allow), but the group and k were chosen on these same weeks, so treat this as a lead, not a proof. 84.6% of the jump is unexplained.
