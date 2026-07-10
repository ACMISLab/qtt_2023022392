/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1096
 * Dataset record id: teacher::codenet_2709eeaa1a83eb7c_variant_b::grounded_direct_v1
 * sample_id: codenet_2709eeaa1a83eb7c_variant_b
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
int filter_and_accumulate_grid(int rows, int cols, const int input[rows][cols], int output[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    unsigned char keep[rows][cols];
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            keep[r][c] = 1;
        }
    }

    int limit = rows < cols ? rows : cols;
    for (int i = 1; i < limit; ++i) {
        if (keep[i][i] && input[i][i] != 0) {
            for (int k = 2; i * k < limit; ++k) {
                keep[i * k][i * k] = 0;
            }
            for (int k = 2; i * k < cols; ++k) {
                keep[i][i * k] = 0;
            }
            for (int k = 2; i * k < rows; ++k) {
                keep[i * k][i] = 0;
            }
        }
    }

    int kept_count = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (!keep[r][c]) {
                output[r][c] = 0;
                continue;
            }

            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    if (keep[nr][nc]) {
                        sum += input[nr][nc];
                    }
                }
            }

            output[r][c] = sum;
            ++kept_count;
        }
    }

    return kept_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filter_and_accumulate_grid(int rows, int cols, const int input[rows][cols], int output[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    unsigned char keep[rows][cols];
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            keep[r][c] = 1;
        }
    }

    int limit = rows < cols ? rows : cols;
    for (int i = 1; i < limit; ++i) {
        if (keep[i][i] && input[i][i] != 0) {
            for (int k = 2; i * k < limit; ++k) {
                keep[i * k][i * k] = 0;
            }
            for (int k = 2; i * k < cols; ++k) {
                keep[i][i * k] = 0;
            }
            for (int k = 2; i * k < rows; ++k) {
                keep[i * k][i] = 0;
            }
        }
    }

    const int *in_base = &input[0][0];
    int *out_base = &output[0][0];
    size_t total = (size_t)rows * (size_t)cols;
    uintptr_t in0 = (uintptr_t)in_base;
    uintptr_t out0 = (uintptr_t)out_base;
    uintptr_t in1 = in0 + total * sizeof(int);
    uintptr_t out1 = out0 + total * sizeof(int);
    int overlap = !(out1 <= in0 || in1 <= out0);

    if (overlap || rows < 3 || cols < 3) {
        int kept_count = 0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                if (!keep[r][c]) {
                    output[r][c] = 0;
                    continue;
                }

                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        if (keep[nr][nc]) {
                            sum += input[nr][nc];
                        }
                    }
                }

                output[r][c] = sum;
                ++kept_count;
            }
        }
        return kept_count;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vint64m2_t vacc_count = __riscv_vmv_v_x_i64m2(0, vlmax);

    int kept_scalar = 0;

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                if (!keep[r][c]) {
                    output[r][c] = 0;
                    continue;
                }

                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        if (keep[nr][nc]) {
                            sum += input[nr][nc];
                        }
                    }
                }

                output[r][c] = sum;
                ++kept_scalar;
            }
            continue;
        }

        {
            int c = 0;
            if (!keep[r][c]) {
                output[r][c] = 0;
            } else {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        if (keep[nr][nc]) {
                            sum += input[nr][nc];
                        }
                    }
                }
                output[r][c] = sum;
                ++kept_scalar;
            }
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

            vuint8mf4_t kc = __riscv_vle8_v_u8mf4((const uint8_t *)&keep[r][c], vl);
            vbool32_t mcenter = __riscv_vmsne_vx_u8mf4_b32(kc, 0, vl);

            vint32m1_t vcount_add = __riscv_vmerge_vvm_i32m1(vzero32, vone, mcenter, vl);
            vint64m2_t vcount64 = __riscv_vsext_vf2_i64m2(vcount_add, vl);
            vacc_count = __riscv_vadd_vv_i64m2(vacc_count, vcount64, vl);

            vuint8mf4_t k00 = __riscv_vle8_v_u8mf4((const uint8_t *)&keep[r - 1][c - 1], vl);
            vuint8mf4_t k01 = __riscv_vle8_v_u8mf4((const uint8_t *)&keep[r - 1][c], vl);
            vuint8mf4_t k02 = __riscv_vle8_v_u8mf4((const uint8_t *)&keep[r - 1][c + 1], vl);
            vuint8mf4_t k10 = __riscv_vle8_v_u8mf4((const uint8_t *)&keep[r][c - 1], vl);
            vuint8mf4_t k11 = kc;
            vuint8mf4_t k12 = __riscv_vle8_v_u8mf4((const uint8_t *)&keep[r][c + 1], vl);
            vuint8mf4_t k20 = __riscv_vle8_v_u8mf4((const uint8_t *)&keep[r + 1][c - 1], vl);
            vuint8mf4_t k21 = __riscv_vle8_v_u8mf4((const uint8_t *)&keep[r + 1][c], vl);
            vuint8mf4_t k22 = __riscv_vle8_v_u8mf4((const uint8_t *)&keep[r + 1][c + 1], vl);

            vbool32_t m00 = __riscv_vmsne_vx_u8mf4_b32(k00, 0, vl);
            vbool32_t m01 = __riscv_vmsne_vx_u8mf4_b32(k01, 0, vl);
            vbool32_t m02 = __riscv_vmsne_vx_u8mf4_b32(k02, 0, vl);
            vbool32_t m10 = __riscv_vmsne_vx_u8mf4_b32(k10, 0, vl);
            vbool32_t m11 = __riscv_vmsne_vx_u8mf4_b32(k11, 0, vl);
            vbool32_t m12 = __riscv_vmsne_vx_u8mf4_b32(k12, 0, vl);
            vbool32_t m20 = __riscv_vmsne_vx_u8mf4_b32(k20, 0, vl);
            vbool32_t m21 = __riscv_vmsne_vx_u8mf4_b32(k21, 0, vl);
            vbool32_t m22 = __riscv_vmsne_vx_u8mf4_b32(k22, 0, vl);

            vint32m1_t in00 = __riscv_vle32_v_i32m1((const int32_t *)&input[r - 1][c - 1], vl);
            vint32m1_t in01 = __riscv_vle32_v_i32m1((const int32_t *)&input[r - 1][c], vl);
            vint32m1_t in02 = __riscv_vle32_v_i32m1((const int32_t *)&input[r - 1][c + 1], vl);
            vint32m1_t in10 = __riscv_vle32_v_i32m1((const int32_t *)&input[r][c - 1], vl);
            vint32m1_t in11 = __riscv_vle32_v_i32m1((const int32_t *)&input[r][c], vl);
            vint32m1_t in12 = __riscv_vle32_v_i32m1((const int32_t *)&input[r][c + 1], vl);
            vint32m1_t in20 = __riscv_vle32_v_i32m1((const int32_t *)&input[r + 1][c - 1], vl);
            vint32m1_t in21 = __riscv_vle32_v_i32m1((const int32_t *)&input[r + 1][c], vl);
            vint32m1_t in22 = __riscv_vle32_v_i32m1((const int32_t *)&input[r + 1][c + 1], vl);

            vint32m1_t v00 = __riscv_vmerge_vvm_i32m1(vzero32, in00, m00, vl);
            vint32m1_t v01 = __riscv_vmerge_vvm_i32m1(vzero32, in01, m01, vl);
            vint32m1_t v02 = __riscv_vmerge_vvm_i32m1(vzero32, in02, m02, vl);
            vint32m1_t v10 = __riscv_vmerge_vvm_i32m1(vzero32, in10, m10, vl);
            vint32m1_t v11 = __riscv_vmerge_vvm_i32m1(vzero32, in11, m11, vl);
            vint32m1_t v12 = __riscv_vmerge_vvm_i32m1(vzero32, in12, m12, vl);
            vint32m1_t v20 = __riscv_vmerge_vvm_i32m1(vzero32, in20, m20, vl);
            vint32m1_t v21 = __riscv_vmerge_vvm_i32m1(vzero32, in21, m21, vl);
            vint32m1_t v22 = __riscv_vmerge_vvm_i32m1(vzero32, in22, m22, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(v00, v01, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v02, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v10, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v11, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v12, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v20, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v21, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v22, vl);

            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vzero32, sum, mcenter, vl);
            __riscv_vse32_v_i32m1((int32_t *)&output[r][c], vout, vl);

            c += (int)vl;
        }

        {
            int clast = cols - 1;
            if (!keep[r][clast]) {
                output[r][clast] = 0;
            } else {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = clast + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        if (keep[nr][nc]) {
                            sum += input[nr][nc];
                        }
                    }
                }
                output[r][clast] = sum;
                ++kept_scalar;
            }
        }
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc_count, vzero64, vlmax);
    int64_t kept_vec = __riscv_vmv_x_s_i64m1_i64(vsum);
    return kept_scalar + (int)kept_vec;
}
