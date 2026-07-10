/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2706
 * Dataset record id: teacher::codenet_63f27545778295ea_variant_b::grounded_direct_v1
 * sample_id: codenet_63f27545778295ea_variant_b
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
int count_similar_neighborhoods(const int *a, const int *b, int rows, int cols, int radius, int max_diff_sum)
{
    if (!a || !b || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int start_r = radius;
    int end_r = rows - radius;
    int start_c = radius;
    int end_c = cols - radius;

    if (start_r >= end_r || start_c >= end_c) {
        return 0;
    }

    int count = 0;

    for (int r = start_r; r < end_r; ++r) {
        for (int c = start_c; c < end_c; ++c) {
            int sum_a = 0;
            int sum_b = 0;

            for (int dr = -radius; dr <= radius; ++dr) {
                int base = (r + dr) * cols;
                for (int dc = -radius; dc <= radius; ++dc) {
                    int idx = base + (c + dc);
                    sum_a += a[idx];
                    sum_b += b[idx];
                }
            }

            int diff = sum_a - sum_b;
            if (diff < 0) {
                diff = -diff;
            }

            if (diff <= max_diff_sum) {
                ++count;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_similar_neighborhoods(const int *a, const int *b, int rows, int cols, int radius, int max_diff_sum)
{
    if (!a || !b || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int start_r = radius;
    int end_r = rows - radius;
    int start_c = radius;
    int end_c = cols - radius;

    if (start_r >= end_r || start_c >= end_c) {
        return 0;
    }

    int width = end_c - start_c;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = start_r; r < end_r; ++r) {
        for (int c = start_c; c < end_c; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end_c - c));

            vint32m1_t sum_a = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t sum_b = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -radius; dr <= radius; ++dr) {
                int base = (r + dr) * cols;
                for (int dc = -radius; dc <= radius; ++dc) {
                    const int32_t *pa = (const int32_t *)(a + base + (c + dc));
                    const int32_t *pb = (const int32_t *)(b + base + (c + dc));
                    vint32m1_t va = __riscv_vle32_v_i32m1(pa, vl);
                    vint32m1_t vb = __riscv_vle32_v_i32m1(pb, vl);
                    sum_a = __riscv_vadd_vv_i32m1(sum_a, va, vl);
                    sum_b = __riscv_vadd_vv_i32m1(sum_b, vb, vl);
                }
            }

            vint32m1_t diff = __riscv_vsub_vv_i32m1(sum_a, sum_b, vl);
            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(diff, 0, vl);
            vint32m1_t vneg = __riscv_vsub_vv_i32m1(__riscv_vmv_v_x_i32m1(0, vl), diff, vl);
            vint32m1_t absdiff = __riscv_vmerge_vvm_i32m1(diff, vneg, m_neg, vl);

            vbool32_t m_ok = __riscv_vmsle_vx_i32m1_b32(absdiff, max_diff_sum, vl);
            vcount = __riscv_vadd_vx_i32m1_m(m_ok, vcount, 1, vl);

            c += (int)vl;
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vcount, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int32_t total = 0;
    __riscv_vse32_v_i32m1(&total, red, 1);
    return (int)total;
}
