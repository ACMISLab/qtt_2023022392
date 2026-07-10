/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0361
 * Dataset record id: teacher::codenet_04f1f187c0bfc2ed_variant_b::grounded_direct_v1
 * sample_id: codenet_04f1f187c0bfc2ed_variant_b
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
void grid_sieve_neighbor_sum(int rows, int cols, const int input[rows][cols], unsigned char mask[rows][cols], int output[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            mask[r][c] = (r > 0 && c > 0) ? 1u : 0u;
        }
    }

    for (int r = 2; r <= (rows - 1) / r; ++r) {
        for (int c = 2; c <= (cols - 1) / c; ++c) {
            if (mask[r][c]) {
                for (int rr = r * 2; rr < rows; rr += r) {
                    for (int cc = c * 2; cc < cols; cc += c) {
                        mask[rr][cc] = 0u;
                    }
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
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
                    if (mask[nr][nc]) {
                        sum += input[nr][nc];
                    }
                }
            }
            output[r][c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void grid_sieve_neighbor_sum(int rows, int cols, const int input[rows][cols], unsigned char mask[rows][cols], int output[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            mask[r][c] = (r > 0 && c > 0) ? 1u : 0u;
        }
    }

    for (int r = 2; r <= (rows - 1) / r; ++r) {
        for (int c = 2; c <= (cols - 1) / c; ++c) {
            if (mask[r][c]) {
                for (int rr = r * 2; rr < rows; rr += r) {
                    for (int cc = c * 2; cc < cols; cc += c) {
                        mask[rr][cc] = 0u;
                    }
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols <= 2) {
            for (int c = 0; c < cols; ++c) {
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
                        if (mask[nr][nc]) {
                            sum += input[nr][nc];
                        }
                    }
                }
                output[r][c] = sum;
            }
            continue;
        }

        {
            int c = 0;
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
                    if (mask[nr][nc]) {
                        sum += input[nr][nc];
                    }
                }
            }
            output[r][0] = sum;
        }

        if (cols > 1) {
            int c = cols - 1;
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
                    if (mask[nr][nc]) {
                        sum += input[nr][nc];
                    }
                }
            }
            output[r][c] = sum;
        }

        const int interior_end = cols - 2;
        int c = 1;
        while (c <= interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c + 1));

            const int *in0 = input[r - 1] + c;
            const int *in1 = input[r] + c;
            const int *in2 = input[r + 1] + c;
            const uint8_t *m0 = mask[r - 1] + c;
            const uint8_t *m1 = mask[r] + c;
            const uint8_t *m2 = mask[r + 1] + c;

            vint32m1_t sum = __riscv_vmv_v_x_i32m1(0, vl);

            vbool32_t mm;
            {
                vuint8mf4_t mb = __riscv_vle8_v_u8mf4(m0 - 1, vl);
                mm = __riscv_vmsne_vx_u8mf4_b32(mb, 0, vl);
                vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(in0 - 1), vl);
                sum = __riscv_vadd_vv_i32m1_m(mm, sum, vin, vl);

                mb = __riscv_vle8_v_u8mf4(m0, vl);
                mm = __riscv_vmsne_vx_u8mf4_b32(mb, 0, vl);
                vin = __riscv_vle32_v_i32m1((const int32_t *)in0, vl);
                sum = __riscv_vadd_vv_i32m1_m(mm, sum, vin, vl);

                mb = __riscv_vle8_v_u8mf4(m0 + 1, vl);
                mm = __riscv_vmsne_vx_u8mf4_b32(mb, 0, vl);
                vin = __riscv_vle32_v_i32m1((const int32_t *)(in0 + 1), vl);
                sum = __riscv_vadd_vv_i32m1_m(mm, sum, vin, vl);
            }

            {
                vuint8mf4_t mb = __riscv_vle8_v_u8mf4(m1 - 1, vl);
                mm = __riscv_vmsne_vx_u8mf4_b32(mb, 0, vl);
                vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(in1 - 1), vl);
                sum = __riscv_vadd_vv_i32m1_m(mm, sum, vin, vl);

                mb = __riscv_vle8_v_u8mf4(m1, vl);
                mm = __riscv_vmsne_vx_u8mf4_b32(mb, 0, vl);
                vin = __riscv_vle32_v_i32m1((const int32_t *)in1, vl);
                sum = __riscv_vadd_vv_i32m1_m(mm, sum, vin, vl);

                mb = __riscv_vle8_v_u8mf4(m1 + 1, vl);
                mm = __riscv_vmsne_vx_u8mf4_b32(mb, 0, vl);
                vin = __riscv_vle32_v_i32m1((const int32_t *)(in1 + 1), vl);
                sum = __riscv_vadd_vv_i32m1_m(mm, sum, vin, vl);
            }

            {
                vuint8mf4_t mb = __riscv_vle8_v_u8mf4(m2 - 1, vl);
                mm = __riscv_vmsne_vx_u8mf4_b32(mb, 0, vl);
                vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(in2 - 1), vl);
                sum = __riscv_vadd_vv_i32m1_m(mm, sum, vin, vl);

                mb = __riscv_vle8_v_u8mf4(m2, vl);
                mm = __riscv_vmsne_vx_u8mf4_b32(mb, 0, vl);
                vin = __riscv_vle32_v_i32m1((const int32_t *)in2, vl);
                sum = __riscv_vadd_vv_i32m1_m(mm, sum, vin, vl);

                mb = __riscv_vle8_v_u8mf4(m2 + 1, vl);
                mm = __riscv_vmsne_vx_u8mf4_b32(mb, 0, vl);
                vin = __riscv_vle32_v_i32m1((const int32_t *)(in2 + 1), vl);
                sum = __riscv_vadd_vv_i32m1_m(mm, sum, vin, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(output[r] + c), sum, vl);
            c += (int)vl;
        }
    }
}
