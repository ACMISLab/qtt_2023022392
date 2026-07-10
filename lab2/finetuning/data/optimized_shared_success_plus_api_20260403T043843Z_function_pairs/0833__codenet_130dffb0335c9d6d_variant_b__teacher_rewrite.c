/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0833
 * Dataset record id: teacher::codenet_130dffb0335c9d6d_variant_b::grounded_direct_v1
 * sample_id: codenet_130dffb0335c9d6d_variant_b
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
int count_prime_dense_neighborhoods(int rows, int cols, const int matrix[rows][cols], int radius, int min_prime_count)
{
    int qualified = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int prime_count = 0;
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            for (int i = r0; i <= r1; ++i) {
                for (int j = c0; j <= c1; ++j) {
                    int v = matrix[i][j];
                    int is_prime = (v >= 2);
                    for (int d = 2; is_prime && d <= v / d; ++d) {
                        if (v % d == 0) {
                            is_prime = 0;
                        }
                    }
                    prime_count += is_prime;
                }
            }

            if (prime_count >= min_prime_count) {
                qualified++;
            }
        }
    }
    return qualified;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_prime_dense_neighborhoods(int rows, int cols, const int matrix[rows][cols], int radius, int min_prime_count)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int prime_flags[rows][cols];
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int v = matrix[i][j];
            int is_prime = (v >= 2);
            for (int d = 2; is_prime && d <= v / d; ++d) {
                if (v % d == 0) {
                    is_prime = 0;
                }
            }
            prime_flags[i][j] = is_prime;
        }
    }

    int qualified = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int prime_count = 0;
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            for (int i = r0; i <= r1; ++i) {
                int width = c1 - c0 + 1;
                if (width <= 0) {
                    continue;
                }

                const size_t vlmax = __riscv_vsetvl_e32m4((size_t)width);
                const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
                vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

                const int32_t *rowp = (const int32_t *)&prime_flags[i][c0];
                for (int j = 0; j < width; j += (int)vlmax) {
                    int rem = width - j;
                    vbool8_t m_act = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)rem, vlmax);
                    vint32m4_t v = __riscv_vle32_v_i32m4_m(m_act, rowp + j, vlmax);
                    v = __riscv_vmerge_vxm_i32m4(v, 0, __riscv_vmnot_m_b8(m_act, vlmax), vlmax);
                    vacc = __riscv_vadd_vv_i32m4(vacc, v, vlmax);
                }

                vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
                vint32m1_t vs = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero1, vlmax);
                int32_t row_sum = 0;
                __riscv_vse32_v_i32m1(&row_sum, vs, 1);
                prime_count += (int)row_sum;

                if (min_prime_count > 0 && prime_count >= min_prime_count) {
                    break;
                }
            }

            if (prime_count >= min_prime_count) {
                ++qualified;
            }
        }
    }

    return qualified;
}
