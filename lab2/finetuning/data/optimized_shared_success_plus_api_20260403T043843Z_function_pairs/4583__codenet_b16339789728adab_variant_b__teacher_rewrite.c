/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4583
 * Dataset record id: teacher::codenet_b16339789728adab_variant_b::grounded_direct_v1
 * sample_id: codenet_b16339789728adab_variant_b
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
void sieve_filtered_neighborhood_sum(const int *src, int rows, int cols, unsigned char *mark, int *dst) {
    if (!src || !mark || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;

    for (int idx = 0; idx < total; ++idx) {
        mark[idx] = (idx >= 2 && (idx & 1)) ? 1u : 0u;
        dst[idx] = 0;
    }
    if (total > 2) {
        mark[2] = 1u;
    }

    for (int i = 3; i * i < total; i += 2) {
        if (mark[i]) {
            for (int j = i * i; j < total; j += 2 * i) {
                mark[j] = 0u;
            }
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int idx = r * cols + c;
            if (!mark[idx]) {
                continue;
            }

            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *p = src + (r + dr) * cols + (c - 1);
                for (int dc = 0; dc < 3; ++dc) {
                    sum += p[dc];
                }
            }
            dst[idx] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_filtered_neighborhood_sum(const int *src, int rows, int cols, unsigned char *mark, int *dst) {
    if (!src || !mark || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;

    for (int idx = 0; idx < total; ++idx) {
        mark[idx] = (idx >= 2 && (idx & 1)) ? 1u : 0u;
        dst[idx] = 0;
    }
    if (total > 2) {
        mark[2] = 1u;
    }

    for (int i = 3; i * i < total; i += 2) {
        if (mark[i]) {
            for (int j = i * i; j < total; j += 2 * i) {
                mark[j] = 0u;
            }
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int32_t *top = (const int32_t *)src + (r - 1) * cols;
        const int32_t *mid = (const int32_t *)src + r * cols;
        const int32_t *bot = (const int32_t *)src + (r + 1) * cols;
        const uint8_t *mrow = (const uint8_t *)mark + r * cols;
        int32_t *drow = (int32_t *)dst + r * cols;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t t0 = __riscv_vle32_v_i32m1(top + (c - 1), vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1(top + c, vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1(top + (c + 1), vl);

            vint32m1_t m0 = __riscv_vle32_v_i32m1(mid + (c - 1), vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1(mid + c, vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1(mid + (c + 1), vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(bot + (c - 1), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(bot + c, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(bot + (c + 1), vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(t0, t1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, t2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b2, vl);

            vuint8mf4_t vmark = __riscv_vle8_v_u8mf4(mrow + c, vl);
            vbool32_t m = __riscv_vmsne_vx_u8mf4_b32(vmark, (uint8_t)0, vl);
            __riscv_vse32_v_i32m1_m(m, drow + c, sum, vl);

            c += (int)vl;
        }
    }
}
