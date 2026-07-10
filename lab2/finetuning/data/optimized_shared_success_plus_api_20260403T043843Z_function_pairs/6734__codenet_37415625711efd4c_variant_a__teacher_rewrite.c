/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6734
 * Dataset record id: teacher::codenet_37415625711efd4c_variant_a::grounded_direct_v1
 * sample_id: codenet_37415625711efd4c_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int reverse_strided_longest_match(const unsigned char *a, int len_a,
                                  const unsigned char *b, int len_b,
                                  int stride_a, int stride_b) {
    if (!a || !b || len_a <= 0 || len_b <= 0 || stride_a <= 0 || stride_b <= 0) {
        return 0;
    }

    int best_run = 0;

    for (int phase_a = 0; phase_a < stride_a; ++phase_a) {
        int start_a = len_a - 1 - phase_a;
        if (start_a < 0) {
            continue;
        }

        for (int phase_b = 0; phase_b < stride_b; ++phase_b) {
            int i = start_a;
            int j = len_b - 1 - phase_b;
            int current_run = 0;

            while (i >= 0 && j >= 0) {
                unsigned char va = *(a + i);
                unsigned char vb = *(b + j);

                if (va == vb) {
                    current_run += 1;
                    if (current_run > best_run) {
                        best_run = current_run;
                    }
                } else {
                    current_run = 0;
                }

                i -= stride_a;
                j -= stride_b;
            }
        }
    }

    return best_run;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reverse_strided_longest_match(const unsigned char *a, int len_a, const unsigned char *b, int len_b, int stride_a, int stride_b)
{
    if (!a || !b || len_a <= 0 || len_b <= 0 || stride_a <= 0 || stride_b <= 0) {
        return 0;
    }

    int best_run = 0;

    for (int phase_a = 0; phase_a < stride_a; ++phase_a) {
        int start_a = len_a - 1 - phase_a;
        if (start_a < 0) {
            continue;
        }

        for (int phase_b = 0; phase_b < stride_b; ++phase_b) {
            int i = start_a;
            int j = len_b - 1 - phase_b;
            int current_run = 0;

            while (i >= 0 && j >= 0) {
                int rem_a = i / stride_a + 1;
                int rem_b = j / stride_b + 1;
                int remaining = (rem_a < rem_b) ? rem_a : rem_b;

                size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);

                const unsigned char *pa = a + i;
                const unsigned char *pb = b + j;

                vuint8m1_t va =
                    __riscv_vlse8_v_u8m1((const uint8_t *)pa,
                                         -(ptrdiff_t)stride_a, vl);
                vuint8m1_t vb =
                    __riscv_vlse8_v_u8m1((const uint8_t *)pb,
                                         -(ptrdiff_t)stride_b, vl);

                vbool8_t m_ne = __riscv_vmsne_vv_u8m1_b8(va, vb, vl);
                long pos = __riscv_vfirst_m_b8(m_ne, vl);

                if (pos < 0) {
                    current_run += (int)vl;
                    if (current_run > best_run) {
                        best_run = current_run;
                    }
                    i -= (int)((ptrdiff_t)vl * (ptrdiff_t)stride_a);
                    j -= (int)((ptrdiff_t)vl * (ptrdiff_t)stride_b);
                } else {
                    current_run += (int)pos;
                    if (current_run > best_run) {
                        best_run = current_run;
                    }
                    current_run = 0;
                    i -= (int)(((ptrdiff_t)pos + 1) * (ptrdiff_t)stride_a);
                    j -= (int)(((ptrdiff_t)pos + 1) * (ptrdiff_t)stride_b);
                }
            }
        }
    }

    return best_run;
}
