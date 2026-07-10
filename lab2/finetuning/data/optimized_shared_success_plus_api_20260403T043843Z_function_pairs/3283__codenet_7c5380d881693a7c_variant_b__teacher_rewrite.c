/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3283
 * Dataset record id: teacher::codenet_7c5380d881693a7c_variant_b::grounded_direct_v1
 * sample_id: codenet_7c5380d881693a7c_variant_b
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
long long count_block_pair_sums(const int matrix[10][10], int target) {
    int sum_hist[37] = {0};

    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            int block_sum = matrix[r][c] + matrix[r][c + 1]
                          + matrix[r + 1][c] + matrix[r + 1][c + 1];
            if (block_sum >= 0 && block_sum <= 36) {
                sum_hist[block_sum]++;
            }
        }
    }

    long long pair_count = 0;
    for (int s1 = 0; s1 <= 36; ++s1) {
        int s2 = target - s1;
        if (s2 < s1 || s2 > 36) {
            continue;
        }
        if (s1 == s2) {
            pair_count += (long long)sum_hist[s1] * (sum_hist[s1] - 1) / 2;
        } else {
            pair_count += (long long)sum_hist[s1] * sum_hist[s2];
        }
    }

    return pair_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_block_pair_sums(const int matrix[10][10], int target)
{
    int sums[81];
    int out = 0;

    for (int r = 0; r < 9; ++r) {
        int c = 0;
        while (c < 9) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(9 - c));
            vint32m1_t v00 = __riscv_vle32_v_i32m1(&matrix[r][c], vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(&matrix[r][c + 1], vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(&matrix[r + 1][c], vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(&matrix[r + 1][c + 1], vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(v00, v01, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);

            __riscv_vse32_v_i32m1(&sums[out], vsum, vl);
            out += (int)vl;
            c += (int)vl;
        }
    }

    int sum_hist[37];
    for (int k = 0; k <= 36; ++k) {
        sum_hist[k] = 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)81);
    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    int full = 81 / (int)vlmax * (int)vlmax;

    for (int k = 0; k <= 36; ++k) {
        vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);

        for (int i = 0; i < full; i += (int)vlmax) {
            vint32m1_t vs = __riscv_vle32_v_i32m1(&sums[i], vlmax);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vs, k, vlmax);
            vacc = __riscv_vadd_vx_u32m1_m(m, vacc, 1, vlmax);
        }

        uint32_t tail = 0;
        for (int i = full; i < 81; ++i) {
            tail += (sums[i] == k);
        }

        vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vlmax);
        uint32_t count = 0;
        __riscv_vse32_v_u32m1(&count, vred, 1);
        sum_hist[k] = (int)(count + tail);
    }

    long long pair_count = 0;
    for (int s1 = 0; s1 <= 36; ++s1) {
        int s2 = target - s1;
        if (s2 < s1 || s2 > 36) {
            continue;
        }
        if (s1 == s2) {
            pair_count += (long long)sum_hist[s1] * (sum_hist[s1] - 1) / 2;
        } else {
            pair_count += (long long)sum_hist[s1] * (long long)sum_hist[s2];
        }
    }

    return pair_count;
}
