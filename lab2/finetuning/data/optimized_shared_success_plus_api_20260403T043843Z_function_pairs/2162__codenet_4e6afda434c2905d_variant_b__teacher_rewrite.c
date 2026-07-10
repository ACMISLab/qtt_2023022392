/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2162
 * Dataset record id: teacher::codenet_4e6afda434c2905d_variant_b::grounded_direct_v1
 * sample_id: codenet_4e6afda434c2905d_variant_b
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
void sieve_style_matrix_filter(int rows, int cols, const int input[rows][cols], int output[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    unsigned char active[rows][cols];

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            active[r][c] = 1u;
        }
    }

    active[0][0] = 0u;
    if (total > 1) {
        int r1 = 1 / cols;
        int c1 = 1 % cols;
        active[r1][c1] = 0u;
    }

    for (int step = 2; step <= total / step; ++step) {
        int sr = step / cols;
        int sc = step % cols;
        if (active[sr][sc]) {
            for (int idx = step * 2; idx < total; idx += step) {
                int r = idx / cols;
                int c = idx % cols;
                active[r][c] = 0u;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int weighted_sum = 0;
            int weight_total = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    int nr = r + dr;
                    int nc = c + dc;
                    if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && active[nr][nc]) {
                        int w = (dr == 0 && dc == 0) ? 4 : 1;
                        weighted_sum += input[nr][nc] * w;
                        weight_total += w;
                    }
                }
            }

            output[r][c] = (weight_total > 0) ? (weighted_sum / weight_total) : 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_style_matrix_filter(int rows, int cols, const int input[rows][cols], int output[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    const int total = rows * cols;
    unsigned char active[rows][cols];

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            active[r][c] = 1u;
        }
    }

    active[0][0] = 0u;
    if (total > 1) {
        int r1 = 1 / cols;
        int c1 = 1 % cols;
        active[r1][c1] = 0u;
    }

    for (int step = 2; step <= total / step; ++step) {
        int sr = step / cols;
        int sc = step % cols;
        if (active[sr][sc]) {
            for (int idx = step * 2; idx < total; idx += step) {
                int r = idx / cols;
                int c = idx % cols;
                active[r][c] = 0u;
            }
        }
    }

    if (rows <= 2 || cols <= 2) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int weighted_sum = 0;
                int weight_total = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nr = r + dr;
                        int nc = c + dc;
                        if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && active[nr][nc]) {
                            int w = (dr == 0 && dc == 0) ? 4 : 1;
                            weighted_sum += input[nr][nc] * w;
                            weight_total += w;
                        }
                    }
                }

                output[r][c] = (weight_total > 0) ? (weighted_sum / weight_total) : 0;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        int r = 0;
        int weighted_sum = 0;
        int weight_total = 0;

        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                int nr = r + dr;
                int nc = c + dc;
                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && active[nr][nc]) {
                    int w = (dr == 0 && dc == 0) ? 4 : 1;
                    weighted_sum += input[nr][nc] * w;
                    weight_total += w;
                }
            }
        }
        output[r][c] = (weight_total > 0) ? (weighted_sum / weight_total) : 0;
    }

    for (int c = 0; c < cols; ++c) {
        int r = rows - 1;
        int weighted_sum = 0;
        int weight_total = 0;

        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                int nr = r + dr;
                int nc = c + dc;
                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && active[nr][nc]) {
                    int w = (dr == 0 && dc == 0) ? 4 : 1;
                    weighted_sum += input[nr][nc] * w;
                    weight_total += w;
                }
            }
        }
        output[r][c] = (weight_total > 0) ? (weighted_sum / weight_total) : 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        {
            int c = 0;
            int weighted_sum = 0;
            int weight_total = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    int nr = r + dr;
                    int nc = c + dc;
                    if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && active[nr][nc]) {
                        int w = (dr == 0 && dc == 0) ? 4 : 1;
                        weighted_sum += input[nr][nc] * w;
                        weight_total += w;
                    }
                }
            }
            output[r][c] = (weight_total > 0) ? (weighted_sum / weight_total) : 0;
        }

        {
            int c = cols - 1;
            int weighted_sum = 0;
            int weight_total = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    int nr = r + dr;
                    int nc = c + dc;
                    if (nr >= 0 && nr < rows && nc >= 0 && nc < cols && active[nr][nc]) {
                        int w = (dr == 0 && dc == 0) ? 4 : 1;
                        weighted_sum += input[nr][nc] * w;
                        weight_total += w;
                    }
                }
            }
            output[r][c] = (weight_total > 0) ? (weighted_sum / weight_total) : 0;
        }

        int act_m1[cols];
        int act_0[cols];
        int act_p1[cols];
        for (int c = 0; c < cols; ++c) {
            act_m1[c] = active[r - 1][c] ? 1 : 0;
            act_0[c] = active[r][c] ? 1 : 0;
            act_p1[c] = active[r + 1][c] ? 1 : 0;
        }

        const int *row_m1 = input[r - 1];
        const int *row_0 = input[r];
        const int *row_p1 = input[r + 1];
        int *row_out = output[r];

        for (int c = 1; c < cols - 1;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vwt = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(act_m1 + c - 1), vl);
            vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c - 1), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vv_i32m1(vin, va, vl), vl);
            vwt = __riscv_vadd_vv_i32m1(vwt, va, vl);

            va = __riscv_vle32_v_i32m1((const int32_t *)(act_m1 + c), vl);
            vin = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vv_i32m1(vin, va, vl), vl);
            vwt = __riscv_vadd_vv_i32m1(vwt, va, vl);

            va = __riscv_vle32_v_i32m1((const int32_t *)(act_m1 + c + 1), vl);
            vin = __riscv_vle32_v_i32m1((const int32_t *)(row_m1 + c + 1), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vv_i32m1(vin, va, vl), vl);
            vwt = __riscv_vadd_vv_i32m1(vwt, va, vl);

            va = __riscv_vle32_v_i32m1((const int32_t *)(act_0 + c - 1), vl);
            vin = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c - 1), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vv_i32m1(vin, va, vl), vl);
            vwt = __riscv_vadd_vv_i32m1(vwt, va, vl);

            va = __riscv_vle32_v_i32m1((const int32_t *)(act_0 + c), vl);
            vin = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c), vl);
            vint32m1_t vcent = __riscv_vmul_vv_i32m1(vin, va, vl);
            vcent = __riscv_vsll_vx_i32m1(vcent, 2, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vcent, vl);
            vint32m1_t vcentw = __riscv_vsll_vx_i32m1(va, 2, vl);
            vwt = __riscv_vadd_vv_i32m1(vwt, vcentw, vl);

            va = __riscv_vle32_v_i32m1((const int32_t *)(act_0 + c + 1), vl);
            vin = __riscv_vle32_v_i32m1((const int32_t *)(row_0 + c + 1), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vv_i32m1(vin, va, vl), vl);
            vwt = __riscv_vadd_vv_i32m1(vwt, va, vl);

            va = __riscv_vle32_v_i32m1((const int32_t *)(act_p1 + c - 1), vl);
            vin = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c - 1), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vv_i32m1(vin, va, vl), vl);
            vwt = __riscv_vadd_vv_i32m1(vwt, va, vl);

            va = __riscv_vle32_v_i32m1((const int32_t *)(act_p1 + c), vl);
            vin = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vv_i32m1(vin, va, vl), vl);
            vwt = __riscv_vadd_vv_i32m1(vwt, va, vl);

            va = __riscv_vle32_v_i32m1((const int32_t *)(act_p1 + c + 1), vl);
            vin = __riscv_vle32_v_i32m1((const int32_t *)(row_p1 + c + 1), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vv_i32m1(vin, va, vl), vl);
            vwt = __riscv_vadd_vv_i32m1(vwt, va, vl);

            vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(vwt, 0, vl);
            vint32m1_t vwt_safe = __riscv_vmerge_vxm_i32m1(vwt, 1, m_zero, vl);
            vint32m1_t vdiv = __riscv_vdiv_vv_i32m1(vsum, vwt_safe, vl);
            vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vdiv, 0, m_zero, vl);

            __riscv_vse32_v_i32m1((int32_t *)(row_out + c), vout, vl);
            c += (int)vl;
        }
    }
}
