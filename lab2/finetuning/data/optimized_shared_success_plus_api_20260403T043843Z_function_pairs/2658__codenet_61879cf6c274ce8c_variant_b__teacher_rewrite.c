/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2658
 * Dataset record id: teacher::codenet_61879cf6c274ce8c_variant_b::grounded_direct_v1
 * sample_id: codenet_61879cf6c274ce8c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void neighborhood_digit_weighted_accumulate(const int *src, int *dst, int rows, int cols) {
    if (!src || !dst || rows <= 0 || cols <= 0) return;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long long center = src[r * cols + c];
            if (center < 0) center = -center;

            long long place = 1;
            int digits = 1;
            for (; place <= center / 10; place *= 10) ++digits;

            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) continue;
                const int *row_ptr = src + nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) continue;
                    acc += row_ptr[nc];
                }
            }

            dst[r * cols + c] = acc * digits;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_digit_weighted_accumulate(const int *src, int *dst, int rows, int cols) {
    if (!src || !dst || rows <= 0 || cols <= 0) return;

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                long long center = src[r * cols + c];
                if (center < 0) center = -center;

                long long place = 1;
                int digits = 1;
                for (; place <= center / 10; place *= 10) ++digits;

                int acc = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) continue;
                    const int *row_ptr = src + nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols) continue;
                        acc += row_ptr[nc];
                    }
                }
                dst[r * cols + c] = acc * digits;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        int r = 0;
        long long center = src[r * cols + c];
        if (center < 0) center = -center;
        long long place = 1;
        int digits = 1;
        for (; place <= center / 10; place *= 10) ++digits;
        int acc = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int nr = r + dr;
            if (nr < 0 || nr >= rows) continue;
            const int *row_ptr = src + nr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = c + dc;
                if (nc < 0 || nc >= cols) continue;
                acc += row_ptr[nc];
            }
        }
        dst[r * cols + c] = acc * digits;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_m1 = src + (r - 1) * cols;
        const int *row_0 = src + r * cols;
        const int *row_p1 = src + (r + 1) * cols;

        {
            int c = 0;
            long long center = src[r * cols + c];
            if (center < 0) center = -center;
            long long place = 1;
            int digits = 1;
            for (; place <= center / 10; place *= 10) ++digits;
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) continue;
                const int *row_ptr = src + nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) continue;
                    acc += row_ptr[nc];
                }
            }
            dst[r * cols + c] = acc * digits;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vuint32m1_t m1_l = __riscv_vle32_v_u32m1((const uint32_t *)(row_m1 + c - 1), vl);
            vuint32m1_t m1_m = __riscv_vle32_v_u32m1((const uint32_t *)(row_m1 + c), vl);
            vuint32m1_t m1_r = __riscv_vle32_v_u32m1((const uint32_t *)(row_m1 + c + 1), vl);
            vuint32m1_t s_m1 = __riscv_vadd_vv_u32m1(m1_l, m1_m, vl);
            s_m1 = __riscv_vadd_vv_u32m1(s_m1, m1_r, vl);

            vuint32m1_t z_l = __riscv_vle32_v_u32m1((const uint32_t *)(row_0 + c - 1), vl);
            vuint32m1_t z_m = __riscv_vle32_v_u32m1((const uint32_t *)(row_0 + c), vl);
            vuint32m1_t z_r = __riscv_vle32_v_u32m1((const uint32_t *)(row_0 + c + 1), vl);
            vuint32m1_t s_0 = __riscv_vadd_vv_u32m1(z_l, z_m, vl);
            s_0 = __riscv_vadd_vv_u32m1(s_0, z_r, vl);

            vuint32m1_t p1_l = __riscv_vle32_v_u32m1((const uint32_t *)(row_p1 + c - 1), vl);
            vuint32m1_t p1_m = __riscv_vle32_v_u32m1((const uint32_t *)(row_p1 + c), vl);
            vuint32m1_t p1_r = __riscv_vle32_v_u32m1((const uint32_t *)(row_p1 + c + 1), vl);
            vuint32m1_t s_p1 = __riscv_vadd_vv_u32m1(p1_l, p1_m, vl);
            s_p1 = __riscv_vadd_vv_u32m1(s_p1, p1_r, vl);

            vuint32m1_t accv = __riscv_vadd_vv_u32m1(s_m1, s_0, vl);
            accv = __riscv_vadd_vv_u32m1(accv, s_p1, vl);

            vuint32m1_t sign = __riscv_vsrl_vx_u32m1(z_m, 31, vl);
            vbool32_t neg_mask = __riscv_vmsne_vx_u32m1_b32(sign, 0u, vl);
            vuint32m1_t vabs = __riscv_vmerge_vvm_u32m1(z_m, __riscv_vrsub_vx_u32m1(z_m, 0u, vl), neg_mask, vl);

            vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vl);
            vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1u, vl);
            vuint32m1_t digits = vone;

            vbool32_t ge;
            ge = __riscv_vmsgeu_vx_u32m1_b32(vabs, 10u, vl);
            digits = __riscv_vadd_vv_u32m1(digits, __riscv_vmerge_vvm_u32m1(vzero, vone, ge, vl), vl);
            ge = __riscv_vmsgeu_vx_u32m1_b32(vabs, 100u, vl);
            digits = __riscv_vadd_vv_u32m1(digits, __riscv_vmerge_vvm_u32m1(vzero, vone, ge, vl), vl);
            ge = __riscv_vmsgeu_vx_u32m1_b32(vabs, 1000u, vl);
            digits = __riscv_vadd_vv_u32m1(digits, __riscv_vmerge_vvm_u32m1(vzero, vone, ge, vl), vl);
            ge = __riscv_vmsgeu_vx_u32m1_b32(vabs, 10000u, vl);
            digits = __riscv_vadd_vv_u32m1(digits, __riscv_vmerge_vvm_u32m1(vzero, vone, ge, vl), vl);
            ge = __riscv_vmsgeu_vx_u32m1_b32(vabs, 100000u, vl);
            digits = __riscv_vadd_vv_u32m1(digits, __riscv_vmerge_vvm_u32m1(vzero, vone, ge, vl), vl);
            ge = __riscv_vmsgeu_vx_u32m1_b32(vabs, 1000000u, vl);
            digits = __riscv_vadd_vv_u32m1(digits, __riscv_vmerge_vvm_u32m1(vzero, vone, ge, vl), vl);
            ge = __riscv_vmsgeu_vx_u32m1_b32(vabs, 10000000u, vl);
            digits = __riscv_vadd_vv_u32m1(digits, __riscv_vmerge_vvm_u32m1(vzero, vone, ge, vl), vl);
            ge = __riscv_vmsgeu_vx_u32m1_b32(vabs, 100000000u, vl);
            digits = __riscv_vadd_vv_u32m1(digits, __riscv_vmerge_vvm_u32m1(vzero, vone, ge, vl), vl);
            ge = __riscv_vmsgeu_vx_u32m1_b32(vabs, 1000000000u, vl);
            digits = __riscv_vadd_vv_u32m1(digits, __riscv_vmerge_vvm_u32m1(vzero, vone, ge, vl), vl);

            vuint32m1_t outv = __riscv_vmul_vv_u32m1(accv, digits, vl);
            __riscv_vse32_v_u32m1((uint32_t *)(dst + r * cols + c), outv, vl);

            c += (int)vl;
        }

        {
            int c_right = cols - 1;
            long long center = src[r * cols + c_right];
            if (center < 0) center = -center;
            long long place = 1;
            int digits = 1;
            for (; place <= center / 10; place *= 10) ++digits;
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) continue;
                const int *row_ptr = src + nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c_right + dc;
                    if (nc < 0 || nc >= cols) continue;
                    acc += row_ptr[nc];
                }
            }
            dst[r * cols + c_right] = acc * digits;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int r = rows - 1;
        long long center = src[r * cols + c];
        if (center < 0) center = -center;
        long long place = 1;
        int digits = 1;
        for (; place <= center / 10; place *= 10) ++digits;
        int acc = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int nr = r + dr;
            if (nr < 0 || nr >= rows) continue;
            const int *row_ptr = src + nr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = c + dc;
                if (nc < 0 || nc >= cols) continue;
                acc += row_ptr[nc];
            }
        }
        dst[r * cols + c] = acc * digits;
    }
}
