/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6127
 * Dataset record id: teacher::codenet_7a7f06390acf2c16_variant_b::whitelist_strict_v1
 * sample_id: codenet_7a7f06390acf2c16_variant_b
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
int blur_and_count_band(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int radius, int low, int high)
{
    if (rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int count = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int weighted_sum = 0;
            int weight_total = 0;

            for (int dr = -radius; dr <= radius; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                for (int dc = -radius; dc <= radius; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    int ar = dr < 0 ? -dr : dr;
                    int ac = dc < 0 ? -dc : dc;
                    int weight = radius + 1 - (ar > ac ? ar : ac);

                    weighted_sum += src[rr][cc] * weight;
                    weight_total += weight;
                }
            }

            int value = weight_total ? (weighted_sum / weight_total) : src[r][c];
            dst[r][c] = value;

            if (value >= low && value <= high) {
                ++count;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blur_and_count_band(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int radius, int low, int high)
{
    if (rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int count = 0;

    for (int r = 0; r < rows; ++r) {
        int weighted_sum[cols];
        int weight_total[cols];

        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&weighted_sum[c], vzero, vl);
            __riscv_vse32_v_i32m1(&weight_total[c], vzero, vl);
            c += (int)vl;
        }

        for (int dr = -radius; dr <= radius; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }

            int ar = dr < 0 ? -dr : dr;

            for (int dc = -radius; dc <= radius; ++dc) {
                int start = dc < 0 ? -dc : 0;
                int end = dc > 0 ? (cols - dc) : cols;
                if (start >= end) {
                    continue;
                }

                int ac = dc < 0 ? -dc : dc;
                int max_ad = ar > ac ? ar : ac;
                int weight = radius + 1 - max_ad;

                for (int c = start; c < end;) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(end - c));

                    vint32m1_t vsum = __riscv_vle32_v_i32m1(&weighted_sum[c], vl);
                    vint32m1_t vwt = __riscv_vle32_v_i32m1(&weight_total[c], vl);
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1(&src[rr][c + dc], vl);

                    vint32m1_t vprod = __riscv_vmul_vx_i32m1(vsrc, weight, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vprod, vl);
                    vwt = __riscv_vadd_vx_i32m1(vwt, weight, vl);

                    __riscv_vse32_v_i32m1(&weighted_sum[c], vsum, vl);
                    __riscv_vse32_v_i32m1(&weight_total[c], vwt, vl);

                    c += (int)vl;
                }
            }
        }

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vws = __riscv_vle32_v_i32m1(&weighted_sum[c], vl);
            vint32m1_t vwt = __riscv_vle32_v_i32m1(&weight_total[c], vl);
            vint32m1_t vval = __riscv_vdiv_vv_i32m1(vws, vwt, vl);

            __riscv_vse32_v_i32m1(&dst[r][c], vval, vl);

            vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(vval, low, vl);
            vbool32_t mle = __riscv_vmsle_vx_i32m1_b32(vval, high, vl);
            vbool32_t minrange = __riscv_vmand_mm_b32(mge, mle, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(minrange, vcnt, 1, vl);

            c += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
        count += __riscv_vmv_x_s_i32m1_i32(vres);
    }

    return count;
}
