/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2212
 * Dataset record id: teacher::codenet_5051ef034b58b730_variant_b::grounded_direct_v1
 * sample_id: codenet_5051ef034b58b730_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
void build_divisor_neighborhood_prefix(int max_base, int max_col,
                                       unsigned char *marks, int mark_stride,
                                       int *prefix, int prefix_stride) {
    if (max_base <= 0 || max_col <= 0 || marks == 0 || prefix == 0) return;
    if (mark_stride < max_col || prefix_stride < max_col) return;

    for (int r = 0; r < max_base; ++r) {
        unsigned char *mrow = marks + r * mark_stride;
        int *prow = prefix + r * prefix_stride;
        for (int c = 0; c < max_col; ++c) {
            mrow[c] = 0;
            prow[c] = 0;
        }
    }

    for (int i = 1; i <= max_base; ++i) {
        unsigned char *mrow = marks + (i - 1) * mark_stride;
        for (int j = i; j < max_col; j += i) {
            mrow[j] = 1;
        }
    }

    for (int r = 0; r < max_base; ++r) {
        int run = 0;
        int *prow = prefix + r * prefix_stride;
        for (int c = 0; c < max_col; ++c) {
            int local = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= max_base) continue;
                unsigned char *nrow = marks + rr * mark_stride;
                if (c > 0) local += nrow[c - 1];
                local += nrow[c];
                if (c + 1 < max_col) local += nrow[c + 1];
            }
            run += local;
            prow[c] = run;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_divisor_neighborhood_prefix(int max_base, int max_col, unsigned char *marks, int mark_stride, int *prefix, int prefix_stride)
{
    if (max_base <= 0 || max_col <= 0 || marks == 0 || prefix == 0) return;
    if (mark_stride < max_col || prefix_stride < max_col) return;

    for (int r = 0; r < max_base; ++r) {
        unsigned char *mrow = marks + r * mark_stride;
        int *prow = prefix + r * prefix_stride;
        for (int c = 0; c < max_col; ++c) {
            mrow[c] = 0;
            prow[c] = 0;
        }
    }

    for (int i = 1; i <= max_base; ++i) {
        unsigned char *mrow = marks + (i - 1) * mark_stride;
        for (int j = i; j < max_col; j += i) {
            mrow[j] = 1;
        }
    }

    for (int r = 0; r < max_base; ++r) {
        int run = 0;
        int *prow = prefix + r * prefix_stride;
        if (max_col > 0) {
            int local = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= max_base) continue;
                unsigned char *nrow = marks + rr * mark_stride;
                local += (int)nrow[0];
                if (max_col > 1) local += (int)nrow[1];
            }
            run += local;
            prow[0] = run;
        }

        const int vec_end = max_col - 1;
        int c = 1;
        while (c < vec_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            if (r > 0) {
                const uint8_t *nrow = (const uint8_t *)(marks + (r - 1) * mark_stride + c);
                vuint8mf4_t v = __riscv_vle8_v_u8mf4(nrow - 1, vl);
                vsum = __riscv_vadd_vx_i32m1_m(__riscv_vmsne_vx_u8mf4_b32(v, 0, vl), vsum, 1, vl);
                v = __riscv_vle8_v_u8mf4(nrow, vl);
                vsum = __riscv_vadd_vx_i32m1_m(__riscv_vmsne_vx_u8mf4_b32(v, 0, vl), vsum, 1, vl);
                v = __riscv_vle8_v_u8mf4(nrow + 1, vl);
                vsum = __riscv_vadd_vx_i32m1_m(__riscv_vmsne_vx_u8mf4_b32(v, 0, vl), vsum, 1, vl);
            }

            {
                const uint8_t *nrow = (const uint8_t *)(marks + r * mark_stride + c);
                vuint8mf4_t v = __riscv_vle8_v_u8mf4(nrow - 1, vl);
                vsum = __riscv_vadd_vx_i32m1_m(__riscv_vmsne_vx_u8mf4_b32(v, 0, vl), vsum, 1, vl);
                v = __riscv_vle8_v_u8mf4(nrow, vl);
                vsum = __riscv_vadd_vx_i32m1_m(__riscv_vmsne_vx_u8mf4_b32(v, 0, vl), vsum, 1, vl);
                v = __riscv_vle8_v_u8mf4(nrow + 1, vl);
                vsum = __riscv_vadd_vx_i32m1_m(__riscv_vmsne_vx_u8mf4_b32(v, 0, vl), vsum, 1, vl);
            }

            if (r + 1 < max_base) {
                const uint8_t *nrow = (const uint8_t *)(marks + (r + 1) * mark_stride + c);
                vuint8mf4_t v = __riscv_vle8_v_u8mf4(nrow - 1, vl);
                vsum = __riscv_vadd_vx_i32m1_m(__riscv_vmsne_vx_u8mf4_b32(v, 0, vl), vsum, 1, vl);
                v = __riscv_vle8_v_u8mf4(nrow, vl);
                vsum = __riscv_vadd_vx_i32m1_m(__riscv_vmsne_vx_u8mf4_b32(v, 0, vl), vsum, 1, vl);
                v = __riscv_vle8_v_u8mf4(nrow + 1, vl);
                vsum = __riscv_vadd_vx_i32m1_m(__riscv_vmsne_vx_u8mf4_b32(v, 0, vl), vsum, 1, vl);
            }

            vint32m1_t vscan = vsum;
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            for (size_t off = 1; off < vl; off <<= 1) {
                vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vscan, off, vl);
                vscan = __riscv_vadd_vv_i32m1(vscan, vshift, vl);
            }

            const vint32m1_t vcarry = __riscv_vmv_v_x_i32m1(run, vl);
            const vint32m1_t vout = __riscv_vadd_vv_i32m1(vscan, vcarry, vl);
            __riscv_vse32_v_i32m1((int32_t *)(prow + c), vout, vl);

            run = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vout, vl - 1, vl));
            c += (int)vl;
        }

        if (max_col > 1) {
            const int last = max_col - 1;
            int local = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= max_base) continue;
                unsigned char *nrow = marks + rr * mark_stride;
                if (max_col > 1) local += (int)nrow[last - 1];
                local += (int)nrow[last];
            }
            run += local;
            prow[last] = run;
        }
    }
}
