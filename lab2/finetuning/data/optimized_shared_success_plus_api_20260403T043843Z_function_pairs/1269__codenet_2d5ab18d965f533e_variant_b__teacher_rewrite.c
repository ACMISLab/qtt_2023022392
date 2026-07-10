/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1269
 * Dataset record id: teacher::codenet_2d5ab18d965f533e_variant_b::grounded_direct_v1
 * sample_id: codenet_2d5ab18d965f533e_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void build_shifted_prefix_matrix(const int *src, int rows, int cols, int *dst, int *out_rows, int *out_cols)
{
    if (rows < 0) rows = 0;
    if (cols < 0) cols = 0;

    int padded_rows = rows + 1;
    int padded_cols = cols + 1;

    *out_rows = padded_rows;
    *out_cols = padded_cols;

    for (int c = 0; c < padded_cols; ++c) {
        dst[c] = 0;
    }

    for (int r = 1; r < padded_rows; ++r) {
        const int *src_row = src + (r - 1) * cols;
        const int *prev_row = dst + (r - 1) * padded_cols;
        int *dst_row = dst + r * padded_cols;
        int running = 0;

        dst_row[0] = 0;
        for (int c = 1; c < padded_cols; ++c) {
            running += src_row[c - 1];
            dst_row[c] = running + prev_row[c];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_shifted_prefix_matrix(const int *src, int rows, int cols, int *dst, int *out_rows, int *out_cols)
{
    if (rows < 0) rows = 0;
    if (cols < 0) cols = 0;

    int padded_rows = rows + 1;
    int padded_cols = cols + 1;

    *out_rows = padded_rows;
    *out_cols = padded_cols;

    int c0 = 0;
    while (c0 < padded_cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(padded_cols - c0));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dst + c0), vzero, vl);
        c0 += (int)vl;
    }

    for (int r = 1; r < padded_rows; ++r) {
        const int *src_row = src + (r - 1) * cols;
        const int *prev_row = dst + (r - 1) * padded_cols;
        int *dst_row = dst + r * padded_cols;
        int running = 0;

        dst_row[0] = 0;

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src_row + c), vl);

            vint32m1_t ps = v;
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            for (size_t off = 1; off < vl; off <<= 1) {
                vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero, ps, off, vl);
                ps = __riscv_vadd_vv_i32m1(ps, shifted, vl);
            }

            if (running != 0) {
                ps = __riscv_vadd_vx_i32m1(ps, running, vl);
            }

            vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(prev_row + c + 1), vl);
            vint32m1_t vout = __riscv_vadd_vv_i32m1(ps, vprev, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst_row + c + 1), vout, vl);

            vint32m1_t lastv = __riscv_vslidedown_vx_i32m1(ps, vl - 1, vl);
            int32_t last[1];
            __riscv_vse32_v_i32m1(last, lastv, 1);
            running = (int)last[0];

            c += (int)vl;
        }
    }
}
