/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2752
 * Dataset record id: teacher::codenet_65ba97f510cb4e9a_variant_b::grounded_direct_v1
 * sample_id: codenet_65ba97f510cb4e9a_variant_b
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
void propagate_block_influence(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r][c] = 0;
        }
    }

    for (int br = 0; br < rows; br += 4) {
        for (int bc = 0; bc < cols; bc += 4) {
            int r_end = (br + 4 < rows) ? (br + 4) : rows;
            int c_end = (bc + 4 < cols) ? (bc + 4) : cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int seed = src[r][c];
                    if (seed == 0) {
                        continue;
                    }

                    int step_r = (r - br) + 1;
                    int step_c = (c - bc) + 1;

                    for (int rr = r; rr < rows; rr += step_r) {
                        for (int cc = c; cc < cols; cc += step_c) {
                            int add = seed;
                            if (rr > 0) {
                                add += src[rr - 1][cc];
                            }
                            if (cc > 0) {
                                add += src[rr][cc - 1];
                            }
                            if (rr + 1 < rows) {
                                add += src[rr + 1][cc];
                            }
                            if (cc + 1 < cols) {
                                add += src[rr][cc + 1];
                            }
                            dst[rr][cc] += add;
                        }
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void propagate_block_influence(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            __riscv_vse32_v_i32m1((int32_t *)&dst[r][c], vzero, vl);
            c += (int)vl;
        }
    }

    for (int br = 0; br < rows; br += 4) {
        for (int bc = 0; bc < cols; bc += 4) {
            int r_end = (br + 4 < rows) ? (br + 4) : rows;
            int c_end = (bc + 4 < cols) ? (bc + 4) : cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int seed = src[r][c];
                    if (seed == 0) {
                        continue;
                    }

                    int step_r = (r - br) + 1;
                    int step_c = (c - bc) + 1;

                    for (int rr = r; rr < rows; rr += step_r) {
                        if (step_c == 1) {
                            int cc = c;

                            if (rr > 0 && rr + 1 < rows) {
                                int interior_start = cc < 1 ? 1 : cc;
                                for (; cc < interior_start && cc < cols; ++cc) {
                                    int add = seed;
                                    add += src[rr - 1][cc];
                                    if (cc > 0) add += src[rr][cc - 1];
                                    add += src[rr + 1][cc];
                                    if (cc + 1 < cols) add += src[rr][cc + 1];
                                    dst[rr][cc] += add;
                                }

                                int interior_end = cols - 1;
                                int vcc = cc;
                                while (vcc < interior_end) {
                                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - vcc));
                                    vint32m1_t vadd = __riscv_vmv_v_x_i32m1(seed, vl);
                                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)&src[rr - 1][vcc], vl);
                                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)&src[rr][vcc - 1], vl);
                                    vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)&src[rr + 1][vcc], vl);
                                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)&src[rr][vcc + 1], vl);
                                    vadd = __riscv_vadd_vv_i32m1(vadd, vup, vl);
                                    vadd = __riscv_vadd_vv_i32m1(vadd, vleft, vl);
                                    vadd = __riscv_vadd_vv_i32m1(vadd, vdown, vl);
                                    vadd = __riscv_vadd_vv_i32m1(vadd, vright, vl);

                                    vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)&dst[rr][vcc], vl);
                                    vdst = __riscv_vadd_vv_i32m1(vdst, vadd, vl);
                                    __riscv_vse32_v_i32m1((int32_t *)&dst[rr][vcc], vdst, vl);

                                    vcc += (int)vl;
                                }
                                cc = vcc;
                            }

                            for (; cc < cols; ++cc) {
                                int add = seed;
                                if (rr > 0) {
                                    add += src[rr - 1][cc];
                                }
                                if (cc > 0) {
                                    add += src[rr][cc - 1];
                                }
                                if (rr + 1 < rows) {
                                    add += src[rr + 1][cc];
                                }
                                if (cc + 1 < cols) {
                                    add += src[rr][cc + 1];
                                }
                                dst[rr][cc] += add;
                            }
                        } else {
                            for (int cc = c; cc < cols; cc += step_c) {
                                int add = seed;
                                if (rr > 0) {
                                    add += src[rr - 1][cc];
                                }
                                if (cc > 0) {
                                    add += src[rr][cc - 1];
                                }
                                if (rr + 1 < rows) {
                                    add += src[rr + 1][cc];
                                }
                                if (cc + 1 < cols) {
                                    add += src[rr][cc + 1];
                                }
                                dst[rr][cc] += add;
                            }
                        }
                    }
                }
            }
        }
    }
}
