/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6877
 * Dataset record id: teacher::codenet_7104b852b66aca91_variant_b::grounded_direct_v1
 * sample_id: codenet_7104b852b66aca91_variant_b
 * split: val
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
long long count_increasing_digit_sums_in_blocks(const int *matrix, int rows, int cols, int block_h, int block_w, int pick_count, int target_sum) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) return 0;
    if (block_h > rows || block_w > cols || pick_count < 0 || pick_count > 10) return 0;
    if (target_sum < 0 || target_sum > 45 || pick_count > block_h * block_w) return 0;

    long long total = 0;

    for (int br = 0; br + block_h <= rows; ++br) {
        for (int bc = 0; bc + block_w <= cols; ++bc) {
            int freq[10] = {0};

            for (int r = 0; r < block_h; ++r) {
                const int *row_ptr = matrix + (br + r) * cols + bc;
                for (int c = 0; c < block_w; ++c) {
                    int v = row_ptr[c];
                    if (v >= 0 && v <= 9) {
                        freq[v]++;
                    }
                }
            }

            long long dp[11][46];
            for (int i = 0; i <= pick_count; ++i) {
                for (int s = 0; s <= target_sum; ++s) {
                    dp[i][s] = 0;
                }
            }
            dp[0][0] = 1;

            for (int digit = 0; digit <= 9; ++digit) {
                if (freq[digit] == 0) continue;
                for (int used = pick_count - 1; used >= 0; --used) {
                    for (int s = target_sum - digit; s >= 0; --s) {
                        if (dp[used][s] != 0) {
                            dp[used + 1][s + digit] += dp[used][s] * (long long)freq[digit];
                        }
                    }
                }
            }

            total += dp[pick_count][target_sum];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_increasing_digit_sums_in_blocks(const int *matrix, int rows, int cols, int block_h, int block_w, int pick_count, int target_sum)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) return 0;
    if (block_h > rows || block_w > cols || pick_count < 0 || pick_count > 10) return 0;
    if (target_sum < 0 || target_sum > 45 || pick_count > block_h * block_w) return 0;

    long long total = 0;

    for (int br = 0; br + block_h <= rows; ++br) {
        for (int bc = 0; bc + block_w <= cols; ++bc) {
            int freq[10] = {0};

            size_t vl_acc = __riscv_vsetvl_e32m1((size_t)block_w);
            vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vl_acc);
            vint32m1_t acc1 = __riscv_vmv_v_x_i32m1(0, vl_acc);
            vint32m1_t acc2 = __riscv_vmv_v_x_i32m1(0, vl_acc);
            vint32m1_t acc3 = __riscv_vmv_v_x_i32m1(0, vl_acc);
            vint32m1_t acc4 = __riscv_vmv_v_x_i32m1(0, vl_acc);
            vint32m1_t acc5 = __riscv_vmv_v_x_i32m1(0, vl_acc);
            vint32m1_t acc6 = __riscv_vmv_v_x_i32m1(0, vl_acc);
            vint32m1_t acc7 = __riscv_vmv_v_x_i32m1(0, vl_acc);
            vint32m1_t acc8 = __riscv_vmv_v_x_i32m1(0, vl_acc);
            vint32m1_t acc9 = __riscv_vmv_v_x_i32m1(0, vl_acc);

            for (int r = 0; r < block_h; ++r) {
                const int32_t *row_ptr = (const int32_t *)(matrix + (br + r) * cols + bc);
                int c = 0;
                while (c < block_w) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - c));
                    vint32m1_t vv = __riscv_vle32_v_i32m1(row_ptr + c, vl);

                    vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(vv, 0, vl);
                    vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(vv, 1, vl);
                    vbool32_t m2 = __riscv_vmseq_vx_i32m1_b32(vv, 2, vl);
                    vbool32_t m3 = __riscv_vmseq_vx_i32m1_b32(vv, 3, vl);
                    vbool32_t m4 = __riscv_vmseq_vx_i32m1_b32(vv, 4, vl);
                    vbool32_t m5 = __riscv_vmseq_vx_i32m1_b32(vv, 5, vl);
                    vbool32_t m6 = __riscv_vmseq_vx_i32m1_b32(vv, 6, vl);
                    vbool32_t m7 = __riscv_vmseq_vx_i32m1_b32(vv, 7, vl);
                    vbool32_t m8 = __riscv_vmseq_vx_i32m1_b32(vv, 8, vl);
                    vbool32_t m9 = __riscv_vmseq_vx_i32m1_b32(vv, 9, vl);

                    acc0 = __riscv_vadd_vx_i32m1_m(m0, acc0, 1, vl);
                    acc1 = __riscv_vadd_vx_i32m1_m(m1, acc1, 1, vl);
                    acc2 = __riscv_vadd_vx_i32m1_m(m2, acc2, 1, vl);
                    acc3 = __riscv_vadd_vx_i32m1_m(m3, acc3, 1, vl);
                    acc4 = __riscv_vadd_vx_i32m1_m(m4, acc4, 1, vl);
                    acc5 = __riscv_vadd_vx_i32m1_m(m5, acc5, 1, vl);
                    acc6 = __riscv_vadd_vx_i32m1_m(m6, acc6, 1, vl);
                    acc7 = __riscv_vadd_vx_i32m1_m(m7, acc7, 1, vl);
                    acc8 = __riscv_vadd_vx_i32m1_m(m8, acc8, 1, vl);
                    acc9 = __riscv_vadd_vx_i32m1_m(m9, acc9, 1, vl);

                    c += (int)vl;
                }
            }

            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl_acc);
            freq[0] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc0, z, vl_acc));
            freq[1] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc1, z, vl_acc));
            freq[2] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc2, z, vl_acc));
            freq[3] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc3, z, vl_acc));
            freq[4] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc4, z, vl_acc));
            freq[5] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc5, z, vl_acc));
            freq[6] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc6, z, vl_acc));
            freq[7] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc7, z, vl_acc));
            freq[8] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc8, z, vl_acc));
            freq[9] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc9, z, vl_acc));

            long long dp[11][46];
            for (int i = 0; i <= pick_count; ++i) {
                int s = 0;
                while (s <= target_sum) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(target_sum - s + 1));
                    vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
                    __riscv_vse64_v_i64m1((int64_t *)&dp[i][s], vz, vl);
                    s += (int)vl;
                }
            }
            dp[0][0] = 1;

            for (int digit = 0; digit <= 9; ++digit) {
                if (freq[digit] == 0) continue;
                long long f = (long long)freq[digit];
                for (int used = pick_count - 1; used >= 0; --used) {
                    for (int s = target_sum - digit; s >= 0; --s) {
                        long long cur = dp[used][s];
                        if (cur != 0) {
                            dp[used + 1][s + digit] += cur * f;
                        }
                    }
                }
            }

            total += dp[pick_count][target_sum];
        }
    }

    return total;
}
