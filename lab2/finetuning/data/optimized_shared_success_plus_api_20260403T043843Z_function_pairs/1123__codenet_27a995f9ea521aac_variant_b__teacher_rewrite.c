/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1123
 * Dataset record id: teacher::codenet_27a995f9ea521aac_variant_b::grounded_direct_v1
 * sample_id: codenet_27a995f9ea521aac_variant_b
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
int neighborhood_box_sum_hits(const int *src, int rows, int cols, int src_stride,
                              int radius, int target, int *dst, int dst_stride, int *prefix) {
    if (!src || !dst || !prefix) return 0;
    if (rows <= 0 || cols <= 0 || radius < 0) return 0;
    if (src_stride < cols || dst_stride < cols) return 0;

    int pcols = cols + 1;
    int total = (rows + 1) * pcols;
    for (int i = 0; i < total; ++i) {
        prefix[i] = 0;
    }

    for (int r = 1; r <= rows; ++r) {
        int row_acc = 0;
        const int *row_ptr = src + (r - 1) * src_stride;
        for (int c = 1; c <= cols; ++c) {
            row_acc += row_ptr[c - 1];
            prefix[r * pcols + c] = prefix[(r - 1) * pcols + c] + row_acc;
        }
    }

    int hits = 0;
    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) r0 = 0;
        if (r1 >= rows) r1 = rows - 1;

        int *dst_row = dst + r * dst_stride;
        for (int c = 0; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            int rr0 = r0;
            int rr1 = r1 + 1;
            int cc0 = c0;
            int cc1 = c1 + 1;

            int block_sum =
                prefix[rr1 * pcols + cc1]
                - prefix[rr0 * pcols + cc1]
                - prefix[rr1 * pcols + cc0]
                + prefix[rr0 * pcols + cc0];

            dst_row[c] = block_sum;
            if (block_sum == target) {
                ++hits;
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_box_sum_hits(const int *src, int rows, int cols, int src_stride, int radius, int target, int *dst, int dst_stride, int *prefix)
{
    if (!src || !dst || !prefix) return 0;
    if (rows <= 0 || cols <= 0 || radius < 0) return 0;
    if (src_stride < cols || dst_stride < cols) return 0;

    int pcols = cols + 1;
    int total = (rows + 1) * pcols;

    int zi = 0;
    while (zi < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - zi));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prefix + zi), vz, vl);
        zi += (int)vl;
    }

    for (int r = 1; r <= rows; ++r) {
        int row_acc = 0;
        const int *row_ptr = src + (r - 1) * src_stride;
        int *pref_cur = prefix + r * pcols;
        const int *pref_prev = prefix + (r - 1) * pcols;
        for (int c = 1; c <= cols; ++c) {
            row_acc += row_ptr[c - 1];
            pref_cur[c] = pref_prev[c] + row_acc;
        }
    }

    int hits = 0;
    int interior_start = radius;
    if (interior_start > cols) interior_start = cols;
    int interior_end = cols - radius;
    if (interior_end < interior_start) interior_end = interior_start;

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) r0 = 0;
        if (r1 >= rows) r1 = rows - 1;

        int rr0 = r0;
        int rr1 = r1 + 1;

        const int *prow0 = prefix + rr0 * pcols;
        const int *prow1 = prefix + rr1 * pcols;
        int *dst_row = dst + r * dst_stride;

        for (int c = 0; c < interior_start; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            int cc0 = c0;
            int cc1 = c1 + 1;
            int block_sum = prow1[cc1] - prow0[cc1] - prow1[cc0] + prow0[cc0];
            dst_row[c] = block_sum;
            if (block_sum == target) ++hits;
        }

        if (interior_start < interior_end) {
            int c = interior_start;
            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(interior_end - interior_start));
            vint32m1_t hit_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

            while (c < interior_end) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                const vint32m1_t v_a =
                    __riscv_vle32_v_i32m1((const int32_t *)(prow1 + (c + radius + 1)), vl);
                const vint32m1_t v_b =
                    __riscv_vle32_v_i32m1((const int32_t *)(prow0 + (c + radius + 1)), vl);
                const vint32m1_t v_c =
                    __riscv_vle32_v_i32m1((const int32_t *)(prow1 + (c - radius)), vl);
                const vint32m1_t v_d =
                    __riscv_vle32_v_i32m1((const int32_t *)(prow0 + (c - radius)), vl);

                vint32m1_t v_sum = __riscv_vsub_vv_i32m1(v_a, v_b, vl);
                v_sum = __riscv_vsub_vv_i32m1(v_sum, v_c, vl);
                v_sum = __riscv_vadd_vv_i32m1(v_sum, v_d, vl);

                __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), v_sum, vl);

                const vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v_sum, target, vl);
                hit_acc = __riscv_vadd_vx_i32m1_m(m, hit_acc, 1, vl);

                c += (int)vl;
            }

            const vint32m1_t red0 = __riscv_vmv_v_x_i32m1(0, vlmax);
            const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(hit_acc, red0, vlmax);
            int32_t partial = 0;
            __riscv_vse32_v_i32m1(&partial, red, 1);
            hits += (int)partial;
        }

        for (int cc = interior_end; cc < cols; ++cc) {
            int c0 = cc - radius;
            int c1 = cc + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            int cc0 = c0;
            int cc1 = c1 + 1;
            int block_sum = prow1[cc1] - prow0[cc1] - prow1[cc0] + prow0[cc0];
            dst_row[cc] = block_sum;
            if (block_sum == target) ++hits;
        }
    }

    return hits;
}
