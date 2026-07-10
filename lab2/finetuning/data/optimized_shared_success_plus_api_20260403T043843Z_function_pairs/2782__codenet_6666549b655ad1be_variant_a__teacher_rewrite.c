/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2782
 * Dataset record id: teacher::codenet_6666549b655ad1be_variant_a::grounded_direct_v1
 * sample_id: codenet_6666549b655ad1be_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int update_strided_histogram(const int *input, int n, int stride,
                             int *keys, int *hist, int max_keys,
                             int *sum_out) {
    if (sum_out) {
        *sum_out = 0;
    }
    if (!input || !keys || !hist || n <= 0 || stride <= 0 || max_keys <= 0) {
        return 0;
    }

    int used = 0;
    for (int i = 0; i < n; i += stride) {
        int value = input[i];
        if (sum_out) {
            *sum_out += value;
        }

        int found = 0;
        for (int j = 0; j < used; ++j) {
            if (keys[j] == value) {
                hist[j] += 1;
                found = 1;
                break;
            }
        }

        if (!found) {
            if (used < max_keys) {
                keys[used] = value;
                hist[used] = 1;
                used += 1;
            } else {
                int min_idx = 0;
                for (int j = 1; j < max_keys; ++j) {
                    if (hist[j] < hist[min_idx]) {
                        min_idx = j;
                    }
                }

                if (value > keys[min_idx]) {
                    keys[min_idx] = value;
                    hist[min_idx] = 1;
                } else {
                    hist[min_idx] -= 1;
                    if (hist[min_idx] < 0) {
                        hist[min_idx] = 0;
                    }
                }
            }
        }
    }

    return used;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_strided_histogram(const int *input, int n, int stride,
                             int *keys, int *hist, int max_keys,
                             int *sum_out)
{
    if (sum_out) {
        *sum_out = 0;
    }
    if (!input || !keys || !hist || n <= 0 || stride <= 0 || max_keys <= 0) {
        return 0;
    }

    int used = 0;
    for (int i = 0; i < n; i += stride) {
        int value = input[i];
        if (sum_out) {
            *sum_out += value;
        }

        int found_idx = -1;
        for (int j = 0; j < used; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(used - j));
            vint32m1_t vkeys = __riscv_vle32_v_i32m1((const int32_t *)(keys + j), vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vkeys, value, vl);
            long first = __riscv_vfirst_m_b32(m, vl);
            if (first >= 0) {
                found_idx = j + (int)first;
                break;
            }
            j += (int)vl;
        }

        if (found_idx >= 0) {
            hist[found_idx] += 1;
            continue;
        }

        if (used < max_keys) {
            keys[used] = value;
            hist[used] = 1;
            used += 1;
        } else {
            int min_idx = 0;
            for (int j = 1; j < max_keys; ++j) {
                if (hist[j] < hist[min_idx]) {
                    min_idx = j;
                }
            }

            if (value > keys[min_idx]) {
                keys[min_idx] = value;
                hist[min_idx] = 1;
            } else {
                hist[min_idx] -= 1;
                if (hist[min_idx] < 0) {
                    hist[min_idx] = 0;
                }
            }
        }
    }

    return used;
}
