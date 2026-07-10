/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4636
 * Dataset record id: teacher::codenet_b33e278ccf1a65d5_variant_b::grounded_direct_v1
 * sample_id: codenet_b33e278ccf1a65d5_variant_b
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
int smooth_blocked_matrix(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    if (rows <= 2 || cols <= 2) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            dst[i][j] = src[i][j];
        }
    }

    int phase = 3;
    int written = 0;

    for (int bi = 1; bi < rows - 1; bi += 2) {
        int block_end_i = bi + 2;
        if (block_end_i > rows - 1) {
            block_end_i = rows - 1;
        }

        for (int i = bi; i < block_end_i; ++i) {
            int stop = cols - 1;
            if ((i % 5) == 2) {
                stop -= 2;
            } else if ((i % 3) == 0) {
                stop -= 1;
            }

            for (int j = 1; j < stop; ++j) {
                int neighborhood = 0;
                for (int di = -1; di <= 1; ++di) {
                    const int *row_ptr = &src[i + di][j - 1];
                    neighborhood += row_ptr[0] + row_ptr[1] + row_ptr[2];
                }

                int weighted = neighborhood - src[i][j];
                int bias = phase * (i - bi + 1) + (j & 1 ? phase : -phase);
                dst[i][j] = (weighted + bias) / 2;
                ++written;

                phase += 2;
                if (phase > 11) {
                    phase = 3;
                }

                if (((i + bi) % 4 == 0 && j >= cols - 3) || ((i % 5) == 2 && j >= cols - 4)) {
                    break;
                }
            }
        }
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_blocked_matrix(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    static const int32_t phase_rot[5][5] = {
        { 3, 5, 7, 9, 11 },
        { 5, 7, 9, 11, 3 },
        { 7, 9, 11, 3, 5 },
        { 9, 11, 3, 5, 7 },
        { 11, 3, 5, 7, 9 },
    };
    static const int32_t parity_even[5] = { 0, 1, 0, 1, 0 };
    static const int32_t parity_odd[5] = { 1, 0, 1, 0, 1 };

    if (rows <= 2 || cols <= 2) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&src[i][j], vl);
            __riscv_vse32_v_i32m1((int32_t *)&dst[i][j], v, vl);
            j += (int)vl;
        }
    }

    int phase_idx = 0;
    int written = 0;

    for (int bi = 1; bi < rows - 1; bi += 2) {
        int block_end_i = bi + 2;
        if (block_end_i > rows - 1) {
            block_end_i = rows - 1;
        }

        for (int i = bi; i < block_end_i; ++i) {
            int stop = cols - 1;
            if ((i % 5) == 2) {
                stop -= 2;
            } else if ((i % 3) == 0) {
                stop -= 1;
            }

            int end_j = stop - 1;
            if (((i + bi) % 4) == 0) {
                int t = cols - 3;
                if (t < end_j) {
                    end_j = t;
                }
            }
            if ((i % 5) == 2) {
                int t = cols - 4;
                if (t < end_j) {
                    end_j = t;
                }
            }

            if (end_j < 1) {
                continue;
            }

            const int mul = i - bi + 1;
            const int32_t base_mul = (int32_t)(mul - 1);

            int j = 1;
            while (j <= end_j) {
                size_t avl = (size_t)(end_j - j + 1);
                if (avl > 5) {
                    avl = 5;
                }
                size_t vl = __riscv_vsetvl_e32m1(avl);

                vint32m1_t r0l = __riscv_vle32_v_i32m1((const int32_t *)&src[i - 1][j - 1], vl);
                vint32m1_t r0c = __riscv_vle32_v_i32m1((const int32_t *)&src[i - 1][j], vl);
                vint32m1_t r0r = __riscv_vle32_v_i32m1((const int32_t *)&src[i - 1][j + 1], vl);

                vint32m1_t r1l = __riscv_vle32_v_i32m1((const int32_t *)&src[i][j - 1], vl);
                vint32m1_t r1c = __riscv_vle32_v_i32m1((const int32_t *)&src[i][j], vl);
                vint32m1_t r1r = __riscv_vle32_v_i32m1((const int32_t *)&src[i][j + 1], vl);

                vint32m1_t r2l = __riscv_vle32_v_i32m1((const int32_t *)&src[i + 1][j - 1], vl);
                vint32m1_t r2c = __riscv_vle32_v_i32m1((const int32_t *)&src[i + 1][j], vl);
                vint32m1_t r2r = __riscv_vle32_v_i32m1((const int32_t *)&src[i + 1][j + 1], vl);

                vint32m1_t s0 = __riscv_vadd_vv_i32m1(r0l, r0c, vl);
                s0 = __riscv_vadd_vv_i32m1(s0, r0r, vl);

                vint32m1_t s1 = __riscv_vadd_vv_i32m1(r1l, r1c, vl);
                s1 = __riscv_vadd_vv_i32m1(s1, r1r, vl);

                vint32m1_t s2 = __riscv_vadd_vv_i32m1(r2l, r2c, vl);
                s2 = __riscv_vadd_vv_i32m1(s2, r2r, vl);

                vint32m1_t neighborhood = __riscv_vadd_vv_i32m1(s0, s1, vl);
                neighborhood = __riscv_vadd_vv_i32m1(neighborhood, s2, vl);

                vint32m1_t neg_center = __riscv_vmul_vx_i32m1(r1c, -1, vl);
                vint32m1_t weighted = __riscv_vadd_vv_i32m1(neighborhood, neg_center, vl);

                vint32m1_t vphase = __riscv_vle32_v_i32m1(phase_rot[phase_idx], vl);
                const int32_t *parity_ptr = (j & 1) ? parity_odd : parity_even;
                vint32m1_t vpar = __riscv_vle32_v_i32m1(parity_ptr, vl);
                vint32m1_t vpar2 = __riscv_vmul_vx_i32m1(vpar, 2, vl);
                vint32m1_t vmul_sign = __riscv_vadd_vv_i32m1(vpar2, __riscv_vmv_v_x_i32m1(base_mul, vl), vl);
                vint32m1_t vbias = __riscv_vmul_vv_i32m1(vphase, vmul_sign, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(weighted, vbias, vl);
                vint32m1_t vout = __riscv_vdiv_vx_i32m1(vsum, 2, vl);
                __riscv_vse32_v_i32m1((int32_t *)&dst[i][j], vout, vl);

                written += (int)vl;
                phase_idx += (int)vl;
                phase_idx %= 5;
                j += (int)vl;
            }
        }
    }

    return written;
}
