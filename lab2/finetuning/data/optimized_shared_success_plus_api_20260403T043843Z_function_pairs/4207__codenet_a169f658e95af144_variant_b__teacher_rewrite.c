/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4207
 * Dataset record id: teacher::codenet_a169f658e95af144_variant_b::grounded_direct_v1
 * sample_id: codenet_a169f658e95af144_variant_b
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
int sieve_like_neighborhood_pass(int rows, int cols, const int src[rows][cols], unsigned char blocked[rows][cols], int accum[rows][cols]) {
    int selected = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            blocked[r][c] = 0;
            accum[r][c] = 0;
        }
    }

    for (int i = 1; i < rows; ++i) {
        for (int j = 1; j < cols; ++j) {
            if (blocked[i][j]) {
                continue;
            }
            if (src[i][j] < src[i - 1][j] || src[i][j] < src[i][j - 1]) {
                continue;
            }

            int local_sum = 0;
            for (int nr = i - 1; nr <= i + 1; ++nr) {
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int nc = j - 1; nc <= j + 1; ++nc) {
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    local_sum += src[nr][nc];
                }
            }
            accum[i][j] = local_sum;
            selected++;

            for (int r = i + i; r < rows; r += i) {
                for (int c = j + j; c < cols; c += j) {
                    blocked[r][c] = 1;
                }
            }
        }
    }

    return selected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_like_neighborhood_pass(int rows, int cols, const int src[rows][cols], unsigned char blocked[rows][cols], int accum[rows][cols])
{
    int selected = 0;

    for (int r = 0; r < rows; ++r) {
        int c0 = 0;
        while (c0 < cols) {
            size_t vl8 = __riscv_vsetvl_e8m1((size_t)(cols - c0));
            vuint8m1_t vz8 = __riscv_vmv_v_x_u8m1((uint8_t)0, vl8);
            __riscv_vse8_v_u8m1((uint8_t *)&blocked[r][c0], vz8, vl8);
            c0 += (int)vl8;
        }

        int c1 = 0;
        while (c1 < cols) {
            size_t vl32 = __riscv_vsetvl_e32m1((size_t)(cols - c1));
            vint32m1_t vz32 = __riscv_vmv_v_x_i32m1(0, vl32);
            __riscv_vse32_v_i32m1((int32_t *)&accum[r][c1], vz32, vl32);
            c1 += (int)vl32;
        }
    }

    for (int i = 1; i < rows; ++i) {
        for (int j = 1; j < cols; ++j) {
            if (blocked[i][j]) {
                continue;
            }
            if (src[i][j] < src[i - 1][j] || src[i][j] < src[i][j - 1]) {
                continue;
            }

            int span = (j + 1 < cols) ? 3 : 2;
            size_t vl = __riscv_vsetvl_e32m1((size_t)span);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
            {
                const int32_t *p = (const int32_t *)&src[i - 1][j - 1];
                vacc = __riscv_vadd_vv_i32m1(vacc, __riscv_vle32_v_i32m1(p, vl), vl);
            }
            {
                const int32_t *p = (const int32_t *)&src[i][j - 1];
                vacc = __riscv_vadd_vv_i32m1(vacc, __riscv_vle32_v_i32m1(p, vl), vl);
            }
            if (i + 1 < rows) {
                const int32_t *p = (const int32_t *)&src[i + 1][j - 1];
                vacc = __riscv_vadd_vv_i32m1(vacc, __riscv_vle32_v_i32m1(p, vl), vl);
            }
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
            int32_t tmp = 0;
            __riscv_vse32_v_i32m1(&tmp, vred, 1);
            int local_sum = (int)tmp;

            accum[i][j] = local_sum;
            selected++;

            for (int r = i + i; r < rows; r += i) {
                int c = j + j;
                if (c >= cols) {
                    continue;
                }
                ptrdiff_t stride_bytes = (ptrdiff_t)j;
                size_t count = (size_t)((cols - c + j - 1) / j);
                uint8_t *base = (uint8_t *)&blocked[r][c];
                size_t done = 0;
                while (done < count) {
                    size_t vl8 = __riscv_vsetvl_e8m1(count - done);
                    vuint8m1_t vones = __riscv_vmv_v_x_u8m1((uint8_t)1, vl8);
                    __riscv_vsse8_v_u8m1(base, stride_bytes, vones, vl8);
                    done += vl8;
                    base += (ptrdiff_t)vl8 * stride_bytes;
                }
            }
        }
    }

    return selected;
}
