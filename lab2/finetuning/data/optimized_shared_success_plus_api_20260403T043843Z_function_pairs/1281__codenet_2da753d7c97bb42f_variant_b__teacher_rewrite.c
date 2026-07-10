/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1281
 * Dataset record id: teacher::codenet_2da753d7c97bb42f_variant_b::grounded_direct_v1
 * sample_id: codenet_2da753d7c97bb42f_variant_b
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
void even_submatrix_sums(const int *matrix,
                         int rows,
                         int cols,
                         const int *queries,
                         int query_count,
                         int *row_even_prefix,
                         int *out_sums) {
    if (query_count <= 0) {
        return;
    }

    if (rows <= 0 || cols <= 0) {
        for (int i = 0; i < query_count; ++i) {
            out_sums[i] = 0;
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int prefix_base = r * (cols + 1);
        row_even_prefix[prefix_base] = 0;
        int acc = 0;
        for (int c = 0; c < cols; ++c) {
            int v = matrix[r * cols + c];
            if ((v & 1) == 0) {
                acc += v;
            }
            row_even_prefix[prefix_base + c + 1] = acc;
        }
    }

    for (int i = 0; i < query_count; ++i) {
        const int *q = queries + i * 4;
        int r0 = q[0];
        int c0 = q[1];
        int r1 = q[2];
        int c1 = q[3];

        if (r0 < 0) r0 = 0;
        if (c0 < 0) c0 = 0;
        if (r1 >= rows) r1 = rows - 1;
        if (c1 >= cols) c1 = cols - 1;

        if (r0 > r1 || c0 > c1) {
            out_sums[i] = 0;
            continue;
        }

        int total = 0;
        for (int r = r0; r <= r1; ++r) {
            int base = r * (cols + 1);
            total += row_even_prefix[base + c1 + 1] - row_even_prefix[base + c0];
        }
        out_sums[i] = total;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void even_submatrix_sums(const int *matrix,
                         int rows,
                         int cols,
                         const int *queries,
                         int query_count,
                         int *row_even_prefix,
                         int *out_sums)
{
    if (query_count <= 0) {
        return;
    }

    if (rows <= 0 || cols <= 0) {
        int i = 0;
        while (i < query_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(query_count - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(out_sums + i, vz, vl);
            i += (int)vl;
        }
        return;
    }

    const int row_stride = cols + 1;

    for (int r = 0; r < rows; ++r) {
        const int prefix_base = r * row_stride;
        row_even_prefix[prefix_base] = 0;

        int acc = 0;
        const int *row_ptr = matrix + r * cols;
        for (int c = 0; c < cols; ++c) {
            const int v = row_ptr[c];
            if ((v & 1) == 0) {
                acc += v;
            }
            row_even_prefix[prefix_base + c + 1] = acc;
        }
    }

    const ptrdiff_t prefix_row_byte_stride = (ptrdiff_t)row_stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < query_count; ++i) {
        const int *q = queries + i * 4;
        int r0 = q[0];
        int c0 = q[1];
        int r1 = q[2];
        int c1 = q[3];

        if (r0 < 0) r0 = 0;
        if (c0 < 0) c0 = 0;
        if (r1 >= rows) r1 = rows - 1;
        if (c1 >= cols) c1 = cols - 1;

        if (r0 > r1 || c0 > c1) {
            out_sums[i] = 0;
            continue;
        }

        const int row_count = r1 - r0 + 1;
        const int *p1 = row_even_prefix + r0 * row_stride + (c1 + 1);
        const int *p0 = row_even_prefix + r0 * row_stride + c0;

        const size_t vlmax = __riscv_vsetvl_e32m4((size_t)row_count);
        const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
        vint32m4_t vsum_acc = __riscv_vmv_v_x_i32m4(0, vlmax);

        for (int base = 0; base < row_count; base += (int)vlmax) {
            const uint32_t remaining = (uint32_t)(row_count - base);
            const vbool8_t m_active = __riscv_vmsltu_vx_u32m4_b8(vid, remaining, vlmax);

            const ptrdiff_t base_off = (ptrdiff_t)base * (ptrdiff_t)row_stride;
            const int *b1 = p1 + base_off;
            const int *b0 = p0 + base_off;

            const vint32m4_t v1 = __riscv_vlse32_v_i32m4_m(m_active, (const int32_t *)b1, prefix_row_byte_stride, vlmax);
            const vint32m4_t v0 = __riscv_vlse32_v_i32m4_m(m_active, (const int32_t *)b0, prefix_row_byte_stride, vlmax);
            const vint32m4_t vdiff = __riscv_vsub_vv_i32m4(v1, v0, vlmax);
            vsum_acc = __riscv_vadd_vv_i32m4_m(m_active, vsum_acc, vdiff, vlmax);
        }

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
        const vint32m1_t vsum_red = __riscv_vredsum_vs_i32m4_i32m1(vsum_acc, vzero, vlmax);
        out_sums[i] = __riscv_vmv_x_s_i32m1_i32(vsum_red);
    }
}
