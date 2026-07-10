/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4087
 * Dataset record id: teacher::codenet_9d3aea1202717565_variant_b::grounded_direct_v1
 * sample_id: codenet_9d3aea1202717565_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
long long count_rowwise_four_element_sums(const int *matrix, int rows, int cols, int target, long long *row_counts) {
    long long grand_total = 0;

    for (int r = 0; r < rows; ++r) {
        int pair_hist[37];
        for (int i = 0; i <= 36; ++i) {
            pair_hist[i] = 0;
        }

        const int *row_ptr = matrix + r * cols;

        for (int a = 0; a < cols; ++a) {
            int va = row_ptr[a];
            if (va < 0 || va > 18) {
                continue;
            }
            for (int b = a + 1; b < cols; ++b) {
                int vb = row_ptr[b];
                if (vb < 0 || vb > 18) {
                    continue;
                }
                pair_hist[va + vb] += 1;
            }
        }

        long long row_total = 0;
        for (int s = 0; s <= 36; ++s) {
            int t = target - s;
            if (t < s) {
                break;
            }
            if (t > 36) {
                continue;
            }
            if (s == t) {
                long long k = pair_hist[s];
                row_total += k * (k - 1) / 2;
            } else {
                row_total += (long long)pair_hist[s] * (long long)pair_hist[t];
            }
        }

        if (row_counts != 0) {
            row_counts[r] = row_total;
        }
        grand_total += row_total;
    }

    return grand_total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_rowwise_four_element_sums(const int *matrix, int rows, int cols, int target, long long *row_counts)
{
    long long grand_total = 0;

    for (int r = 0; r < rows; ++r) {
        int freq[19] = {0};
        const int *row_ptr = matrix + r * cols;

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);

            vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(v, 0, vl);
            vbool32_t m_lt19 = __riscv_vmslt_vx_i32m1_b32(v, 19, vl);
            vbool32_t m_valid = __riscv_vmand_mm_b32(m_ge0, m_lt19, vl);

            for (int val = 0; val <= 18; ++val) {
                vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(v, val, vl);
                vbool32_t m = __riscv_vmand_mm_b32(m_valid, m_eq, vl);
                freq[val] += (int)__riscv_vcpop_m_b32(m, vl);
            }

            c += (int)vl;
        }

        int pair_hist[37];
        for (int i = 0; i <= 36; ++i) {
            pair_hist[i] = 0;
        }

        for (int a = 0; a <= 18; ++a) {
            int fa = freq[a];
            if (fa <= 0) {
                continue;
            }
            if (fa > 1) {
                pair_hist[a + a] += (fa * (fa - 1)) / 2;
            }
            for (int b = a + 1; b <= 18; ++b) {
                int fb = freq[b];
                if (fb <= 0) {
                    continue;
                }
                pair_hist[a + b] += fa * fb;
            }
        }

        long long row_total = 0;
        for (int s = 0; s <= 36; ++s) {
            int t = target - s;
            if (t < s) {
                break;
            }
            if (t > 36) {
                continue;
            }
            if (s == t) {
                long long k = pair_hist[s];
                row_total += k * (k - 1) / 2;
            } else {
                row_total += (long long)pair_hist[s] * (long long)pair_hist[t];
            }
        }

        if (row_counts != 0) {
            row_counts[r] = row_total;
        }
        grand_total += row_total;
    }

    return grand_total;
}
