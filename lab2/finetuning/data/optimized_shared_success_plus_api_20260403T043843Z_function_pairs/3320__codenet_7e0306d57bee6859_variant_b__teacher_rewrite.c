/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3320
 * Dataset record id: teacher::codenet_7e0306d57bee6859_variant_b::grounded_direct_v1
 * sample_id: codenet_7e0306d57bee6859_variant_b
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
unsigned int count_neighborhood_consistency(const int *a, const int *b, int rows, int cols, int stride, int tolerance)
{
    if (!a || !b || rows < 3 || cols < 3 || stride < cols || tolerance < 0) {
        return 0U;
    }

    unsigned int hit = 0U;

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int sum_a = 0;
            int sum_b = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * stride + (c - 1);
                for (int dc = 0; dc < 3; ++dc) {
                    sum_a += a[base + dc];
                    sum_b += b[base + dc];
                }
            }

            int diff = sum_a - sum_b;
            if (diff < 0) {
                diff = -diff;
            }
            if (diff <= tolerance) {
                ++hit;
            }
        }
    }

    return hit;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned int count_neighborhood_consistency(const int *a, const int *b, int rows, int cols, int stride, int tolerance)
{
    if (!a || !b || rows < 3 || cols < 3 || stride < cols || tolerance < 0) {
        return 0U;
    }

    const int interior_cols = cols - 2;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)interior_cols);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        int c = 0;
        while (c < interior_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_cols - c));
            vint32m1_t sum_a_vec = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t sum_b_vec = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_a = a + (r + dr) * stride + c;
                const int *row_b = b + (r + dr) * stride + c;

                vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(row_a), vl);
                vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(row_a + 1), vl);
                vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(row_a + 2), vl);
                vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(row_b), vl);
                vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(row_b + 1), vl);
                vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(row_b + 2), vl);

                vint32m1_t a01 = __riscv_vadd_vv_i32m1(a0, a1, vl);
                vint32m1_t b01 = __riscv_vadd_vv_i32m1(b0, b1, vl);
                vint32m1_t row_sum_a = __riscv_vadd_vv_i32m1(a01, a2, vl);
                vint32m1_t row_sum_b = __riscv_vadd_vv_i32m1(b01, b2, vl);

                sum_a_vec = __riscv_vadd_vv_i32m1(sum_a_vec, row_sum_a, vl);
                sum_b_vec = __riscv_vadd_vv_i32m1(sum_b_vec, row_sum_b, vl);
            }

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(sum_a_vec, sum_b_vec, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, __riscv_vneg_v_i32m1(vdiff, vl), mneg, vl);
            vbool32_t mok = __riscv_vmsle_vx_i32m1_b32(vabs, tolerance, vl);
            vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vone, mok, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vadd, vl);

            c += (int)vl;
        }
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t out;
    __riscv_vse32_v_i32m1(&out, red, 1);
    return (unsigned int)out;
}
