/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4429
 * Dataset record id: teacher::codenet_ab73f5885d3afe81_variant_b::grounded_direct_v1
 * sample_id: codenet_ab73f5885d3afe81_variant_b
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
long long block_lcm_signature(int rows, int cols, int block_h, int block_w, const int matrix[rows][cols]) {
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || block_h > rows || block_w > cols) {
        return 0;
    }

    long long result = 0;

    for (int br = 0; br + block_h <= rows; br += block_h) {
        for (int bc = 0; bc + block_w <= cols; bc += block_w) {
            long long block_sum = 0;
            for (int r = 0; r < block_h; ++r) {
                for (int c = 0; c < block_w; ++c) {
                    block_sum += matrix[br + r][bc + c];
                }
            }

            if (block_sum < 0) {
                block_sum = -block_sum;
            }
            if (block_sum == 0) {
                continue;
            }

            if (result == 0) {
                result = block_sum;
                continue;
            }

            long long a = result;
            long long b = block_sum;
            long long step = (a > b) ? a : b;
            int merged = 0;

            if (a <= 9223372036854775807LL / b) {
                long long limit = a * b;
                for (long long candidate = step; candidate <= limit; candidate += step) {
                    if (candidate % a == 0 && candidate % b == 0) {
                        result = candidate;
                        merged = 1;
                        break;
                    }
                }
            }

            if (!merged) {
                long long x = a;
                long long y = b;
                while (y != 0) {
                    long long t = x % y;
                    x = y;
                    y = t;
                }
                result = (a / x) * b;
            }
        }
    }

    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long block_lcm_signature(int rows, int cols, int block_h, int block_w, const int matrix[rows][cols])
{
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || block_h > rows || block_w > cols) {
        return 0;
    }

    long long result = 0;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint64m1_t vzero_i64 = __riscv_vmv_v_x_i64m1(0, 1);

    for (int br = 0; br + block_h <= rows; br += block_h) {
        for (int bc = 0; bc + block_w <= cols; bc += block_w) {
            long long block_sum = 0;

            for (int r = 0; r < block_h; ++r) {
                const int *row_ptr = &matrix[br + r][bc];
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

                for (int c = 0; c < block_w; c += (int)vlmax) {
                    int remaining = block_w - c;
                    vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(
                        vid, (unsigned int)remaining, vlmax);

                    vint32m1_t v32 = __riscv_vle32_v_i32m1_m(m_active, row_ptr + c, vlmax);
                    vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v32, 0, vlmax);
                    vacc = __riscv_vadd_vv_i64m2_m(m_active, vacc, v64, vlmax);
                }

                vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero_i64, vlmax);
                long long lane_sum = __riscv_vmv_x_s_i64m1_i64(vsum);
                block_sum += lane_sum;
            }

            if (block_sum < 0) {
                block_sum = -block_sum;
            }
            if (block_sum == 0) {
                continue;
            }

            if (result == 0) {
                result = block_sum;
                continue;
            }

            long long a = result;
            long long b = block_sum;
            long long step = (a > b) ? a : b;
            int merged = 0;

            if (a <= 9223372036854775807LL / b) {
                long long limit = a * b;
                for (long long candidate = step; candidate <= limit; candidate += step) {
                    if (candidate % a == 0 && candidate % b == 0) {
                        result = candidate;
                        merged = 1;
                        break;
                    }
                }
            }

            if (!merged) {
                long long x = a;
                long long y = b;
                while (y != 0) {
                    long long t = x % y;
                    x = y;
                    y = t;
                }
                result = (a / x) * b;
            }
        }
    }

    return result;
}
