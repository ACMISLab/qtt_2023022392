/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6450
 * Dataset record id: teacher::codenet_134ce23f6f83d965_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_134ce23f6f83d965_variant_b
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
int evaluate_patch_right_angle_activity(int rows, int cols, const int grid[rows][cols], int activity[rows][cols]) {
    int total_score = 0;

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            activity[i][j] = 0;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int i = 1; i < rows - 1; ++i) {
        for (int j = 1; j < cols - 1; ++j) {
            long long diff[8];
            long long sq[8];
            int right_count = 0;
            int neighborhood_sum = 0;

            diff[0] = (long long)grid[i][j] - grid[i - 1][j];
            diff[1] = (long long)grid[i][j] - grid[i + 1][j];
            diff[2] = (long long)grid[i][j] - grid[i][j - 1];
            diff[3] = (long long)grid[i][j] - grid[i][j + 1];
            diff[4] = (long long)grid[i][j] - grid[i - 1][j - 1];
            diff[5] = (long long)grid[i][j] - grid[i - 1][j + 1];
            diff[6] = (long long)grid[i][j] - grid[i + 1][j - 1];
            diff[7] = (long long)grid[i][j] - grid[i + 1][j + 1];

            for (int k = 0; k < 8; ++k) {
                long long v = diff[k];
                if (v < 0) {
                    v = -v;
                }
                sq[k] = v * v;
            }

            for (int a = 0; a < 8; ++a) {
                for (int b = a + 1; b < 8; ++b) {
                    for (int c = 0; c < 8; ++c) {
                        if (c == a || c == b) {
                            continue;
                        }
                        if (sq[a] + sq[b] == sq[c]) {
                            ++right_count;
                        }
                    }
                }
            }

            for (int di = -1; di <= 1; ++di) {
                for (int dj = -1; dj <= 1; ++dj) {
                    neighborhood_sum += grid[i + di][j + dj];
                }
            }

            activity[i][j] = right_count + neighborhood_sum / 3;
            total_score += activity[i][j];
        }
    }

    return total_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evaluate_patch_right_angle_activity(int rows, int cols, const int grid[rows][cols], int activity[rows][cols])
{
    int total_score = 0;

    {
        int32_t *act = (int32_t *)&activity[0][0];
        size_t total = (rows > 0 && cols > 0) ? ((size_t)rows * (size_t)cols) : 0;
        size_t i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m8(total - i);
            vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8(act + i, vzero, vl);
            i += vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int i = 1; i < rows - 1; ++i) {
        for (int j = 1; j < cols - 1; ++j) {
            const int center_i32 = grid[i][j];

            int64_t diff[8];
            diff[0] = (int64_t)center_i32 - (int64_t)grid[i - 1][j];
            diff[1] = (int64_t)center_i32 - (int64_t)grid[i + 1][j];
            diff[2] = (int64_t)center_i32 - (int64_t)grid[i][j - 1];
            diff[3] = (int64_t)center_i32 - (int64_t)grid[i][j + 1];
            diff[4] = (int64_t)center_i32 - (int64_t)grid[i - 1][j - 1];
            diff[5] = (int64_t)center_i32 - (int64_t)grid[i - 1][j + 1];
            diff[6] = (int64_t)center_i32 - (int64_t)grid[i + 1][j - 1];
            diff[7] = (int64_t)center_i32 - (int64_t)grid[i + 1][j + 1];

            int64_t sq[8];
            size_t off = 0;
            while (off < 8) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(8 - off));
                vint64m1_t vdiff = __riscv_vle64_v_i64m1((const int64_t *)(diff + off), vl);
                vbool64_t m_neg = __riscv_vmslt_vx_i64m1_b64(vdiff, 0, vl);
                vint64m1_t vabs = __riscv_vmerge_vvm_i64m1(vdiff, __riscv_vneg_v_i64m1(vdiff, vl), m_neg, vl);
                vint64m1_t vsq = __riscv_vmul_vv_i64m1(vabs, vabs, vl);
                __riscv_vse64_v_i64m1(sq + off, vsq, vl);
                off += vl;
            }

            int right_count = 0;
            for (int a = 0; a < 8; ++a) {
                for (int b = a + 1; b < 8; ++b) {
                    int64_t sum = sq[a] + sq[b];
                    int matches = 0;
                    size_t k = 0;
                    while (k < 8) {
                        size_t vl = __riscv_vsetvl_e64m1((size_t)(8 - k));
                        vint64m1_t vchunk = __riscv_vle64_v_i64m1((const int64_t *)(sq + k), vl);
                        vbool64_t m_eq = __riscv_vmseq_vx_i64m1_b64(vchunk, sum, vl);
                        matches += (int)__riscv_vcpop_m_b64(m_eq, vl);
                        k += vl;
                    }
                    matches -= (sq[a] == sum) ? 1 : 0;
                    matches -= (sq[b] == sum) ? 1 : 0;
                    right_count += matches;
                }
            }

            int neighborhood_sum =
                grid[i - 1][j - 1] + grid[i - 1][j] + grid[i - 1][j + 1] + grid[i][j - 1] +
                center_i32 + grid[i][j + 1] + grid[i + 1][j - 1] + grid[i + 1][j] + grid[i + 1][j + 1];

            int val = right_count + neighborhood_sum / 3;
            activity[i][j] = val;
            total_score += val;
        }
    }

    return total_score;
}
