/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6576
 * Dataset record id: teacher::codenet_15ffad8c91d4a8d7_variant_b::typed_lane_retry_v1
 * sample_id: codenet_15ffad8c91d4a8d7_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
void prime_weighted_neighborhood(int rows, int cols, const float input[rows][cols], float output[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int max_dim = (rows > cols) ? rows : cols;
    unsigned char is_prime[max_dim + 1];

    for (int i = 0; i <= max_dim; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    if (max_dim >= 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; p <= max_dim; ++p) {
        if (is_prime[p]) {
            for (int multiple = p + p; multiple <= max_dim; multiple += p) {
                is_prime[multiple] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float acc = input[r][c] * 4.0f;
            if (r > 0) {
                acc += input[r - 1][c];
            }
            if (r + 1 < rows) {
                acc += input[r + 1][c];
            }
            if (c > 0) {
                acc += input[r][c - 1];
            }
            if (c + 1 < cols) {
                acc += input[r][c + 1];
            }

            int rr = r + 1;
            int cc = c + 1;
            float scale = 1.0f;
            if (is_prime[rr]) {
                scale += 0.20f;
            }
            if (is_prime[cc]) {
                scale += 0.15f;
            }

            output[r][c] = acc * scale * 0.125f;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_weighted_neighborhood(int rows, int cols, const float input[rows][cols], float output[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int max_dim = (rows > cols) ? rows : cols;
    unsigned char is_prime[max_dim + 1];

    for (int i = 0; i <= max_dim; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    if (max_dim >= 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; p <= max_dim; ++p) {
        if (is_prime[p]) {
            for (int multiple = p + p; multiple <= max_dim; multiple += p) {
                is_prime[multiple] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        float row_prime_bonus = is_prime[r + 1] ? 0.20f : 0.0f;
        float row_scale_base = 1.0f + row_prime_bonus;

        if (cols == 1) {
            float acc = input[r][0] * 4.0f;
            if (r > 0) {
                acc += input[r - 1][0];
            }
            if (r + 1 < rows) {
                acc += input[r + 1][0];
            }
            float scale = row_scale_base;
            if (is_prime[1]) {
                scale += 0.15f;
            }
            output[r][0] = acc * scale * 0.125f;
            continue;
        }

        {
            float acc = input[r][0] * 4.0f;
            if (r > 0) {
                acc += input[r - 1][0];
            }
            if (r + 1 < rows) {
                acc += input[r + 1][0];
            }
            acc += input[r][1];

            float scale = row_scale_base;
            if (is_prime[1]) {
                scale += 0.15f;
            }
            output[r][0] = acc * scale * 0.125f;
        }

        int c = 1;
        int interior_end = cols - 1;
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

            vfloat32m1_t v_center = __riscv_vle32_v_f32m1(&input[r][c], vl);
            vfloat32m1_t v_left = __riscv_vle32_v_f32m1(&input[r][c - 1], vl);
            vfloat32m1_t v_right = __riscv_vle32_v_f32m1(&input[r][c + 1], vl);

            vfloat32m1_t v_acc = __riscv_vfmul_vf_f32m1(v_center, 4.0f, vl);

            if (r > 0) {
                vfloat32m1_t v_up = __riscv_vle32_v_f32m1(&input[r - 1][c], vl);
                v_acc = __riscv_vfadd_vv_f32m1(v_acc, v_up, vl);
            }
            if (r + 1 < rows) {
                vfloat32m1_t v_down = __riscv_vle32_v_f32m1(&input[r + 1][c], vl);
                v_acc = __riscv_vfadd_vv_f32m1(v_acc, v_down, vl);
            }

            v_acc = __riscv_vfadd_vv_f32m1(v_acc, v_left, vl);
            v_acc = __riscv_vfadd_vv_f32m1(v_acc, v_right, vl);

            vfloat32m1_t v_scale = __riscv_vfmv_v_f_f32m1(row_scale_base, vl);
            vuint8mf4_t v_prime = __riscv_vle8_v_u8mf4(&is_prime[c + 1], vl);
            vbool32_t m_col_prime = __riscv_vmsne_vx_u8mf4_b32(v_prime, 0, vl);
            v_scale = __riscv_vfadd_vf_f32m1_m(m_col_prime, v_scale, 0.15f, vl);
            v_scale = __riscv_vfmul_vf_f32m1(v_scale, 0.125f, vl);

            vfloat32m1_t v_out = __riscv_vfmul_vv_f32m1(v_acc, v_scale, vl);
            __riscv_vse32_v_f32m1(&output[r][c], v_out, vl);

            c += (int)vl;
        }

        {
            int last = cols - 1;
            float acc = input[r][last] * 4.0f;
            if (r > 0) {
                acc += input[r - 1][last];
            }
            if (r + 1 < rows) {
                acc += input[r + 1][last];
            }
            acc += input[r][last - 1];

            float scale = row_scale_base;
            if (is_prime[last + 1]) {
                scale += 0.15f;
            }
            output[r][last] = acc * scale * 0.125f;
        }
    }
}
