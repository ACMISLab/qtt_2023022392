/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2452
 * Dataset record id: teacher::codenet_5912a28d515c25a4_variant_b::grounded_direct_v1
 * sample_id: codenet_5912a28d515c25a4_variant_b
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
int relax_grid_blocks(int rows, int cols, int repeats, int limit, const int input[rows][cols], int output[rows][cols], int scratch[rows][cols]) {
    if (!input || !output || !scratch || rows < 3 || cols < 3 || repeats <= 0 || limit < 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            output[r][c] = input[r][c];
        }
    }

    for (int i = 0; i < repeats; ++i) {
        for (int r = 0; r < rows; ++r) {
            scratch[r][0] = output[r][0];
            scratch[r][cols - 1] = output[r][cols - 1];
        }
        for (int c = 0; c < cols; ++c) {
            scratch[0][c] = output[0][c];
            scratch[rows - 1][c] = output[rows - 1][c];
        }

        long long delta_sum = 0;

        for (int rb = 1; rb < rows - 1; rb += 2) {
            int r_end = rb + 2;
            if (r_end > rows - 1) {
                r_end = rows - 1;
            }

            for (int cb = 1; cb < cols - 1; cb += 2) {
                int c_end = cb + 2;
                if (c_end > cols - 1) {
                    c_end = cols - 1;
                }

                for (int r = rb; r < r_end; ++r) {
                    for (int c = cb; c < c_end; ++c) {
                        int blended = output[r][c] * 4
                                    + output[r - 1][c]
                                    + output[r + 1][c]
                                    + output[r][c - 1]
                                    + output[r][c + 1];
                        int next = (blended >= 0) ? (blended + 4) / 8 : (blended - 4) / 8;
                        scratch[r][c] = next;

                        long long diff = (long long)next - (long long)output[r][c];
                        if (diff < 0) {
                            diff = -diff;
                        }
                        delta_sum += diff;
                    }
                }
            }
        }

        if (delta_sum > (long long)limit) {
            return 0;
        }

        for (int r = 1; r < rows - 1; ++r) {
            for (int c = 1; c < cols - 1; ++c) {
                output[r][c] = scratch[r][c];
            }
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_grid_blocks(int rows, int cols, int repeats, int limit, const int input[rows][cols], int output[rows][cols], int scratch[rows][cols])
{
    if (!input || !output || !scratch || rows < 3 || cols < 3 || repeats <= 0 || limit < 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)&input[r][c], vl);
            __riscv_vse32_v_i32m1((int32_t *)&output[r][c], vin, vl);
            c += (int)vl;
        }
    }

    for (int i = 0; i < repeats; ++i) {
        for (int r = 0; r < rows; ++r) {
            scratch[r][0] = output[r][0];
            scratch[r][cols - 1] = output[r][cols - 1];
        }

        int ctop = 0;
        while (ctop < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - ctop));
            vint32m1_t vtop = __riscv_vle32_v_i32m1((const int32_t *)&output[0][ctop], vl);
            vint32m1_t vbot = __riscv_vle32_v_i32m1((const int32_t *)&output[rows - 1][ctop], vl);
            __riscv_vse32_v_i32m1((int32_t *)&scratch[0][ctop], vtop, vl);
            __riscv_vse32_v_i32m1((int32_t *)&scratch[rows - 1][ctop], vbot, vl);
            ctop += (int)vl;
        }

        size_t vlmax64 = __riscv_vsetvl_e64m2((size_t)-1);
        vint64m2_t vdelta = __riscv_vmv_v_x_i64m2(0, vlmax64);

        for (int r = 1; r < rows - 1; ++r) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)&output[r][c], vl);
                vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)&output[r - 1][c], vl);
                vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)&output[r + 1][c], vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)&output[r][c - 1], vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)&output[r][c + 1], vl);

                vint32m1_t vblend = __riscv_vmul_vx_i32m1(vcenter, 4, vl);
                vblend = __riscv_vadd_vv_i32m1(vblend, vup, vl);
                vblend = __riscv_vadd_vv_i32m1(vblend, vdown, vl);
                vblend = __riscv_vadd_vv_i32m1(vblend, vleft, vl);
                vblend = __riscv_vadd_vv_i32m1(vblend, vright, vl);

                vbool32_t neg_mask = __riscv_vmslt_vx_i32m1_b32(vblend, 0, vl);
                vint32m1_t vy = __riscv_vadd_vx_i32m1(vblend, 4, vl);
                vy = __riscv_vadd_vx_i32m1_m(neg_mask, vy, -8, vl);

                vint32m1_t vsign = __riscv_vsra_vx_i32m1(vy, 31, vl);
                vint32m1_t vbias = __riscv_vand_vx_i32m1(vsign, 7, vl);
                vy = __riscv_vadd_vv_i32m1(vy, vbias, vl);
                vint32m1_t vnext = __riscv_vsra_vx_i32m1(vy, 3, vl);

                __riscv_vse32_v_i32m1((int32_t *)&scratch[r][c], vnext, vl);

                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vnext, vcenter, vl);
                vbool32_t diff_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vabs = __riscv_vrsub_vx_i32m1_m(diff_neg, vdiff, 0, vl);

                vint64m2_t vabs64 = __riscv_vwadd_vx_i64m2(vabs, 0, vl);
                vdelta = __riscv_vadd_vv_i64m2(vdelta, vabs64, vl);

                c += (int)vl;
            }
        }

        size_t vlred = __riscv_vsetvl_e64m2((size_t)-1);
        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlred);
        vint64m1_t vsum64 = __riscv_vredsum_vs_i64m2_i64m1(vdelta, vzero64, vlred);
        long long delta_sum = (long long)__riscv_vmv_x_s_i64m1_i64(vsum64);

        if (delta_sum > (long long)limit) {
            return 0;
        }

        for (int r = 1; r < rows - 1; ++r) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)&scratch[r][c], vl);
                __riscv_vse32_v_i32m1((int32_t *)&output[r][c], vrow, vl);
                c += (int)vl;
            }
        }
    }

    return 1;
}
