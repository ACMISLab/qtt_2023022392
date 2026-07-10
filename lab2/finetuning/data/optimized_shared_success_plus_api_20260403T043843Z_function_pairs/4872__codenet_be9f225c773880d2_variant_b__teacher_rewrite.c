/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4872
 * Dataset record id: teacher::codenet_be9f225c773880d2_variant_b::grounded_direct_v1
 * sample_id: codenet_be9f225c773880d2_variant_b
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
int build_prime_hit_neighborhood(
    int n,
    int rows,
    int cols,
    unsigned char prime_flags[],
    int hit_map[rows][cols],
    int neighborhood_sum[rows][cols]
) {
    int prime_count = 0;
    long long matrix_size_ll = (long long)rows * (long long)cols;

    if (n < 0) {
        return 0;
    }

    for (int i = 0; i <= n; ++i) {
        prime_flags[i] = (i >= 2) ? 1u : 0u;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            hit_map[r][c] = 0;
            neighborhood_sum[r][c] = 0;
        }
    }

    if (n < 2 || matrix_size_ll <= 0 || matrix_size_ll > 2147483647LL) {
        return 0;
    }

    int matrix_size = (int)matrix_size_ll;

    for (int i = 2; i <= n; ++i) {
        if (prime_flags[i]) {
            ++prime_count;
            for (long long j = (long long)i * 2; j <= (long long)n; j += i) {
                int idx = (int)j;
                prime_flags[idx] = 0u;

                int local = (idx - 1) % matrix_size;
                int rr = local / cols;
                int cc = local % cols;
                hit_map[rr][cc] += 1;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int acc = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    acc += hit_map[rr][cc];
                }
            }

            neighborhood_sum[r][c] = acc;
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_prime_hit_neighborhood(int n, int rows, int cols, unsigned char prime_flags[], int hit_map[rows][cols], int neighborhood_sum[rows][cols])
{
    int prime_count = 0;
    long long matrix_size_ll = (long long)rows * (long long)cols;

    if (n < 0) {
        return 0;
    }

    if (n >= 0) {
        prime_flags[0] = 0u;
    }
    if (n >= 1) {
        prime_flags[1] = 0u;
    }
    for (int i = 2; i <= n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)((n + 1) - i));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1u, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(prime_flags + i), vone, vl);
        i += (int)vl;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&hit_map[r][c], vzero, vl);
            __riscv_vse32_v_i32m1(&neighborhood_sum[r][c], vzero, vl);
            c += (int)vl;
        }
    }

    if (n < 2 || matrix_size_ll <= 0 || matrix_size_ll > 2147483647LL) {
        return 0;
    }

    int matrix_size = (int)matrix_size_ll;

    for (int i = 2; i <= n; ++i) {
        if (prime_flags[i]) {
            ++prime_count;
            for (long long j = (long long)i * 2; j <= (long long)n; j += i) {
                int idx = (int)j;
                prime_flags[idx] = 0u;

                int local = (idx - 1) % matrix_size;
                int rr = local / cols;
                int cc = local % cols;
                hit_map[rr][cc] += 1;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols <= 2) {
            for (int c = 0; c < cols; ++c) {
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;
                int acc = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        acc += hit_map[rr][cc];
                    }
                }
                neighborhood_sum[r][c] = acc;
            }
        } else {
            {
                int c = 0;
                int r0 = r - 1;
                int r1 = r + 1;
                int c0 = 0;
                int c1 = 1;
                int acc = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        acc += hit_map[rr][cc];
                    }
                }
                neighborhood_sum[r][c] = acc;
            }

            int c = 1;
            int interior_end = cols - 1;
            int *row_m1 = &hit_map[r - 1][0];
            int *row_0 = &hit_map[r][0];
            int *row_p1 = &hit_map[r + 1][0];
            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                vint32m1_t v_m1 = __riscv_vle32_v_i32m1(row_m1 + c, vl);
                vint32m1_t v_0 = __riscv_vle32_v_i32m1(row_0 + c, vl);
                vint32m1_t v_p1 = __riscv_vle32_v_i32m1(row_p1 + c, vl);

                const int s_m1_l = row_m1[c - 1];
                const int s_0_l = row_0[c - 1];
                const int s_p1_l = row_p1[c - 1];

                const int s_m1_r = row_m1[c + (int)vl];
                const int s_0_r = row_0[c + (int)vl];
                const int s_p1_r = row_p1[c + (int)vl];

                const vint32m1_t v_m1_l = __riscv_vslide1up_vx_i32m1(v_m1, s_m1_l, vl);
                const vint32m1_t v_0_l = __riscv_vslide1up_vx_i32m1(v_0, s_0_l, vl);
                const vint32m1_t v_p1_l = __riscv_vslide1up_vx_i32m1(v_p1, s_p1_l, vl);

                const vint32m1_t v_m1_r = __riscv_vslide1down_vx_i32m1(v_m1, s_m1_r, vl);
                const vint32m1_t v_0_r = __riscv_vslide1down_vx_i32m1(v_0, s_0_r, vl);
                const vint32m1_t v_p1_r = __riscv_vslide1down_vx_i32m1(v_p1, s_p1_r, vl);

                vint32m1_t sum_m1 = __riscv_vadd_vv_i32m1(v_m1_l, v_m1, vl);
                sum_m1 = __riscv_vadd_vv_i32m1(sum_m1, v_m1_r, vl);

                vint32m1_t sum_0 = __riscv_vadd_vv_i32m1(v_0_l, v_0, vl);
                sum_0 = __riscv_vadd_vv_i32m1(sum_0, v_0_r, vl);

                vint32m1_t sum_p1 = __riscv_vadd_vv_i32m1(v_p1_l, v_p1, vl);
                sum_p1 = __riscv_vadd_vv_i32m1(sum_p1, v_p1_r, vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(sum_m1, sum_0, vl);
                sum = __riscv_vadd_vv_i32m1(sum, sum_p1, vl);

                __riscv_vse32_v_i32m1(&neighborhood_sum[r][c], sum, vl);
                c += (int)vl;
            }

            {
                int c_last = cols - 1;
                int r0 = r - 1;
                int r1 = r + 1;
                int c0 = c_last - 1;
                int c1 = c_last;
                int acc = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        acc += hit_map[rr][cc];
                    }
                }
                neighborhood_sum[r][c_last] = acc;
            }
        }
    }

    return prime_count;
}
