/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6705
 * Dataset record id: teacher::codenet_2e816cc4ab7277ad_variant_b::grounded_direct_v1
 * sample_id: codenet_2e816cc4ab7277ad_variant_b
 * split: val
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
int count_neighborhood_consistent_hits(const int *a, const int *b, int rows, int cols, int stride) {
    int hits = 0;
    for (int i = 1; i < rows - 1; ++i) {
        for (int j = 1; j < cols - 1; ++j) {
            int idx = i * stride + j;
            int sum_a = a[idx] + a[idx - 1] + a[idx + 1] + a[idx - stride] + a[idx + stride];
            int sum_b = b[idx] + b[idx - 1] + b[idx + 1] + b[idx - stride] + b[idx + stride];
            if (a[idx] == b[idx] && sum_a == sum_b) {
                ++hits;
            }
        }
    }
    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_neighborhood_consistent_hits(const int *a, const int *b, int rows, int cols, int stride)
{
    if (rows <= 2 || cols <= 2) {
        return 0;
    }

    int inner = cols - 2;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)inner);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i < rows - 1; ++i) {
        int idx = i * stride + 1;
        const int *ac = a + idx;
        const int *bc = b + idx;

        int remaining = inner;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t a_c = __riscv_vle32_v_i32m1(ac, vl);
            vint32m1_t a_l = __riscv_vle32_v_i32m1(ac - 1, vl);
            vint32m1_t a_r = __riscv_vle32_v_i32m1(ac + 1, vl);
            vint32m1_t a_u = __riscv_vle32_v_i32m1(ac - stride, vl);
            vint32m1_t a_d = __riscv_vle32_v_i32m1(ac + stride, vl);

            vint32m1_t b_c = __riscv_vle32_v_i32m1(bc, vl);
            vint32m1_t b_l = __riscv_vle32_v_i32m1(bc - 1, vl);
            vint32m1_t b_r = __riscv_vle32_v_i32m1(bc + 1, vl);
            vint32m1_t b_u = __riscv_vle32_v_i32m1(bc - stride, vl);
            vint32m1_t b_d = __riscv_vle32_v_i32m1(bc + stride, vl);

            vint32m1_t sum_a = __riscv_vadd_vv_i32m1(a_c, a_l, vl);
            sum_a = __riscv_vadd_vv_i32m1(sum_a, a_r, vl);
            sum_a = __riscv_vadd_vv_i32m1(sum_a, a_u, vl);
            sum_a = __riscv_vadd_vv_i32m1(sum_a, a_d, vl);

            vint32m1_t sum_b = __riscv_vadd_vv_i32m1(b_c, b_l, vl);
            sum_b = __riscv_vadd_vv_i32m1(sum_b, b_r, vl);
            sum_b = __riscv_vadd_vv_i32m1(sum_b, b_u, vl);
            sum_b = __riscv_vadd_vv_i32m1(sum_b, b_d, vl);

            vbool32_t m0 = __riscv_vmseq_vv_i32m1_b32(a_c, b_c, vl);
            vbool32_t m1 = __riscv_vmseq_vv_i32m1_b32(sum_a, sum_b, vl);
            vbool32_t m = __riscv_vmand_mm_b32(m0, m1, vl);

            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t inc = __riscv_vmerge_vvm_i32m1(zeros, ones, m, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, inc, vl);

            ac += (ptrdiff_t)vl;
            bc += (ptrdiff_t)vl;
            remaining -= (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
