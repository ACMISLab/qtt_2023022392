/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3770
 * Dataset record id: teacher::codenet_90d588e3a2de2631_variant_b::grounded_direct_v1
 * sample_id: codenet_90d588e3a2de2631_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_int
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
void accumulateCharNeighborhoodMatrix(int matrix[26][26], const char *s, int length, int radius, int sign) {
    if (matrix == 0 || s == 0 || length <= 0 || radius <= 0) {
        return;
    }

    for (int i = 0; i < length; ++i) {
        int center = (int)(unsigned char)s[i] - 'a';
        if ((unsigned)center >= 26u) {
            continue;
        }

        int left = i - radius;
        int right = i + radius;
        if (left < 0) {
            left = 0;
        }
        if (right >= length) {
            right = length - 1;
        }

        for (int j = left; j <= right; ++j) {
            if (j == i) {
                continue;
            }

            int neighbor = (int)(unsigned char)s[j] - 'a';
            if ((unsigned)neighbor < 26u) {
                matrix[center][neighbor] += sign;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulateCharNeighborhoodMatrix(int matrix[26][26], const char *s, int length, int radius, int sign)
{
    if (matrix == 0 || s == 0 || length <= 0 || radius <= 0) {
        return;
    }

    int32_t counts[26];
    size_t z = 0;
    while (z < 26u) {
        size_t vl = __riscv_vsetvl_e32m1(26u - z);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(&counts[z], vz, vl);
        z += vl;
    }

    int left = 0;
    int right = radius;
    if (right >= length) {
        right = length - 1;
    }

    for (int j = 0; j <= right; ++j) {
        unsigned idx = (unsigned)((unsigned char)s[j] - (unsigned char)'a');
        if (idx < 26u) {
            counts[idx] += 1;
        }
    }

    for (int i = 0; i < length; ++i) {
        unsigned center_u = (unsigned)((unsigned char)s[i] - (unsigned char)'a');
        if (center_u < 26u) {
            int center = (int)center_u;
            counts[center] -= 1;

            size_t k = 0;
            while (k < 26u) {
                size_t vl = __riscv_vsetvl_e32m1(26u - k);
                vint32m1_t vcnt = __riscv_vle32_v_i32m1(&counts[k], vl);
                vint32m1_t vdelta = __riscv_vmul_vx_i32m1(vcnt, sign, vl);
                vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)&matrix[center][k], vl);
                vint32m1_t vnew = __riscv_vadd_vv_i32m1(vrow, vdelta, vl);
                __riscv_vse32_v_i32m1((int32_t *)&matrix[center][k], vnew, vl);
                k += vl;
            }

            counts[center] += 1;
        }

        int next_left = (i + 1) - radius;
        if (next_left < 0) {
            next_left = 0;
        }
        int next_right = (i + 1) + radius;
        if (next_right >= length) {
            next_right = length - 1;
        }

        while (right < next_right) {
            ++right;
            unsigned idx = (unsigned)((unsigned char)s[right] - (unsigned char)'a');
            if (idx < 26u) {
                counts[idx] += 1;
            }
        }
        while (left < next_left) {
            unsigned idx = (unsigned)((unsigned char)s[left] - (unsigned char)'a');
            if (idx < 26u) {
                counts[idx] -= 1;
            }
            ++left;
        }
    }
}
