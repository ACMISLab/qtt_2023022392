/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4850
 * Dataset record id: teacher::codenet_bddb374c9eb468f7_variant_b::grounded_direct_v1
 * sample_id: codenet_bddb374c9eb468f7_variant_b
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
int propagate_strided_blocks(int rows, int cols, const int src[rows][cols], int acc[rows][cols]) {
    int checksum = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            acc[r][c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int v = src[r][c];
            if (v > 0) {
                int step_r = r + 1;
                int step_c = c + 1;

                for (int br = r; br < rows; br += step_r) {
                    for (int bc = c; bc < cols; bc += step_c) {
                        int r_limit = br + 2;
                        int c_limit = bc + 2;
                        if (r_limit > rows) r_limit = rows;
                        if (c_limit > cols) c_limit = cols;

                        for (int rr = br; rr < r_limit; ++rr) {
                            for (int cc = bc; cc < c_limit; ++cc) {
                                acc[rr][cc] += v;
                            }
                        }
                    }
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            checksum += acc[r][c];
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int propagate_strided_blocks(int rows, int cols, const int src[rows][cols], int acc[rows][cols])
{
    int checksum = 0;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            __riscv_vse32_v_i32m1((int32_t *)&acc[r][c], vzero, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int v = src[r][c];
            if (v > 0) {
                int step_r = r + 1;
                int step_c = c + 1;

                for (int br = r; br < rows; br += step_r) {
                    for (int bc = c; bc < cols; bc += step_c) {
                        int r_limit = br + 2;
                        int c_limit = bc + 2;
                        if (r_limit > rows) r_limit = rows;
                        if (c_limit > cols) c_limit = cols;

                        for (int rr = br; rr < r_limit; ++rr) {
                            int cc = bc;
                            while (cc < c_limit) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)(c_limit - cc));
                                vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)&acc[rr][cc], vl);
                                va = __riscv_vadd_vx_i32m1(va, (int32_t)v, vl);
                                __riscv_vse32_v_i32m1((int32_t *)&acc[rr][cc], va, vl);
                                cc += (int)vl;
                            }
                        }
                    }
                }
            }
        }
    }

    vint32m1_t vsum = vzero;
    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)&acc[r][c], vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, va, vl);
            c += (int)vl;
        }
    }
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    checksum = (int)__riscv_vmv_x_s_i32m1_i32(vres);

    return checksum;
}
