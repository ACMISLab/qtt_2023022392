/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0539
 * Dataset record id: teacher::codenet_119ead0e1da8759f_variant_b::grounded_direct_v1
 * sample_id: codenet_119ead0e1da8759f_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int build_inverse_prefix_matrix(const int *src, int rows, int cols, int mod, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0 || mod <= 1) {
        return -1;
    }

    int invertible_count = 0;
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * cols + c;
            int a = src[idx] % mod;
            if (a < 0) {
                a += mod;
            }

            int inv = 0;
            if (a != 0) {
                int cand = 1;
                int checked = 0;
                while (checked < mod) {
                    long long prod = (long long)a * cand;
                    int rem = (int)(prod % mod);
                    if (rem < 0) {
                        rem += mod;
                    }
                    if (rem == 1) {
                        inv = cand;
                        break;
                    }
                    cand++;
                    checked++;
                }
            }

            dst[idx] = inv;
            if (inv != 0) {
                invertible_count++;
            }
            c++;
        }
        r++;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * cols + c;
            int up = (r > 0) ? dst[(r - 1) * cols + c] : 0;
            int left = (c > 0) ? dst[idx - 1] : 0;
            int diag = (r > 0 && c > 0) ? dst[(r - 1) * cols + (c - 1)] : 0;
            dst[idx] = dst[idx] + up + left - diag;
            c++;
        }
        r++;
    }

    return invertible_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_inverse_prefix_matrix(const int *src, int rows, int cols, int mod, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || mod <= 1) {
        return -1;
    }

    int invertible_count = 0;

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            int a = src[idx] % mod;
            if (a < 0) {
                a += mod;
            }

            int inv = 0;
            if (a != 0) {
                int cand = 1;
                int checked = 0;
                while (checked < mod) {
                    long long prod = (long long)a * cand;
                    int rem = (int)(prod % mod);
                    if (rem < 0) {
                        rem += mod;
                    }
                    if (rem == 1) {
                        inv = cand;
                        break;
                    }
                    ++cand;
                    ++checked;
                }
            }

            dst[idx] = inv;
            if (inv != 0) {
                ++invertible_count;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *row = dst + r * cols;
        int carry = 0;
        for (int c = 0; c < cols; ++c) {
            carry += row[c];
            row[c] = carry;
        }

        if (r > 0) {
            int *prev = dst + (r - 1) * cols;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vcur = __riscv_vle32_v_i32m1(row + c, vl);
                vint32m1_t vup = __riscv_vle32_v_i32m1(prev + c, vl);
                vint32m1_t vout = __riscv_vadd_vv_i32m1(vcur, vup, vl);
                __riscv_vse32_v_i32m1(row + c, vout, vl);
                c += (int)vl;
            }
        }
    }

    return invertible_count;
}
