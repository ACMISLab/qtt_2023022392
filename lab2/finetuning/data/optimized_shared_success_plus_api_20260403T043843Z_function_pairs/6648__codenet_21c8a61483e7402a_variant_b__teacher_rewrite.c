/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6648
 * Dataset record id: teacher::codenet_21c8a61483e7402a_variant_b::signature_locked_retry_v1
 * sample_id: codenet_21c8a61483e7402a_variant_b
 * split: val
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
int build_quadruple_sum_density(int n, int density[19][19]) {
    int left_count[19];
    int right_count[19];
    int joint[19][19];
    int i, j, a, b, c, d, di, dj;
    int total = 0;

    for (i = 0; i < 19; ++i) {
        left_count[i] = 0;
        right_count[i] = 0;
        for (j = 0; j < 19; ++j) {
            joint[i][j] = 0;
            density[i][j] = 0;
        }
    }

    for (a = 0; a < 10; ++a) {
        for (b = 0; b < 10; ++b) {
            left_count[a + b] += 1;
        }
    }

    for (c = 0; c < 10; ++c) {
        for (d = 0; d < 10; ++d) {
            right_count[c + d] += 1;
        }
    }

    for (i = 0; i < 19; ++i) {
        for (j = 0; j < 19; ++j) {
            joint[i][j] = left_count[i] * right_count[j];
        }
    }

    for (i = 0; i < 19; ++i) {
        int col = n - i;
        if (col >= 0 && col < 19) {
            total += joint[i][col];
        }
    }

    for (i = 0; i < 19; ++i) {
        for (j = 0; j < 19; ++j) {
            int local_sum = 0;
            for (di = -1; di <= 1; ++di) {
                int ni = i + di;
                if (ni < 0 || ni >= 19) {
                    continue;
                }
                for (dj = -1; dj <= 1; ++dj) {
                    int nj = j + dj;
                    if (nj < 0 || nj >= 19) {
                        continue;
                    }
                    local_sum += joint[ni][nj];
                }
            }
            density[i][j] = local_sum;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_quadruple_sum_density(int n, int density[19][19])
{
    int left_count[19];
    int right_count[19];
    int joint[19][19];
    int i, j, a, b, c, d, di, dj;
    int total = 0;

    for (i = 0; i < 19; ++i) {
        left_count[i] = 0;
        right_count[i] = 0;
        j = 0;
        while (j < 19) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(19 - j));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&joint[i][j], vz, vl);
            __riscv_vse32_v_i32m1(&density[i][j], vz, vl);
            j += (int)vl;
        }
    }

    for (a = 0; a < 10; ++a) {
        for (b = 0; b < 10; ++b) {
            left_count[a + b] += 1;
        }
    }

    for (c = 0; c < 10; ++c) {
        for (d = 0; d < 10; ++d) {
            right_count[c + d] += 1;
        }
    }

    for (i = 0; i < 19; ++i) {
        int li = left_count[i];
        j = 0;
        while (j < 19) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(19 - j));
            vint32m1_t vr = __riscv_vle32_v_i32m1(&right_count[j], vl);
            vint32m1_t vp = __riscv_vmul_vx_i32m1(vr, li, vl);
            __riscv_vse32_v_i32m1(&joint[i][j], vp, vl);
            j += (int)vl;
        }
    }

    for (i = 0; i < 19; ++i) {
        int col = n - i;
        if (col >= 0 && col < 19) {
            total += joint[i][col];
        }
    }

    for (i = 0; i < 19; ++i) {
        if (i == 0 || i == 18) {
            for (j = 0; j < 19; ++j) {
                int local_sum = 0;
                for (di = -1; di <= 1; ++di) {
                    int ni = i + di;
                    if (ni < 0 || ni >= 19) {
                        continue;
                    }
                    for (dj = -1; dj <= 1; ++dj) {
                        int nj = j + dj;
                        if (nj < 0 || nj >= 19) {
                            continue;
                        }
                        local_sum += joint[ni][nj];
                    }
                }
                density[i][j] = local_sum;
            }
            continue;
        }

        density[i][0] = joint[i - 1][0] + joint[i - 1][1] + joint[i][0] + joint[i][1] +
                        joint[i + 1][0] + joint[i + 1][1];

        j = 1;
        while (j < 18) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(18 - j));

            const int *t = &joint[i - 1][j];
            const int *m = &joint[i][j];
            const int *b2 = &joint[i + 1][j];

            vint32m1_t t_l = __riscv_vle32_v_i32m1(t - 1, vl);
            vint32m1_t t_m = __riscv_vle32_v_i32m1(t, vl);
            vint32m1_t t_r = __riscv_vle32_v_i32m1(t + 1, vl);

            vint32m1_t m_l = __riscv_vle32_v_i32m1(m - 1, vl);
            vint32m1_t m_m = __riscv_vle32_v_i32m1(m, vl);
            vint32m1_t m_r = __riscv_vle32_v_i32m1(m + 1, vl);

            vint32m1_t b_l = __riscv_vle32_v_i32m1(b2 - 1, vl);
            vint32m1_t b_m = __riscv_vle32_v_i32m1(b2, vl);
            vint32m1_t b_r = __riscv_vle32_v_i32m1(b2 + 1, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(t_l, t_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, t_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b_r, vl);

            __riscv_vse32_v_i32m1(&density[i][j], sum, vl);
            j += (int)vl;
        }

        density[i][18] = joint[i - 1][17] + joint[i - 1][18] + joint[i][17] + joint[i][18] +
                         joint[i + 1][17] + joint[i + 1][18];
    }

    return total;
}
