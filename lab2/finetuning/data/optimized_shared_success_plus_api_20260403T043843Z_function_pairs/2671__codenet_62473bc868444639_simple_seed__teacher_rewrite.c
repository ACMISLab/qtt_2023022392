/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2671
 * Dataset record id: teacher::codenet_62473bc868444639_simple_seed::grounded_direct_v1
 * sample_id: codenet_62473bc868444639_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void subtract_decimal_digits(int n, const int *restrict a, const int *restrict b, int *restrict c) {
    for (int i = 0; i < n; ++i) {
        c[i] = a[i];
    }
    for (int i = n - 1; i > 0; --i) {
        int t = c[i] - b[i];
        int borrow = (t < 0);
        c[i] = t + borrow * 10;
        c[i - 1] -= borrow;
    }
    c[0] -= b[0];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void subtract_decimal_digits(int n, const int *restrict a, const int *restrict b, int *restrict c)
{
    if (n <= 0) {
        return;
    }

    int borrow_in = 0;
    const ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(int);

    for (int end = n - 1; end >= 1; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)end);

        vint32m1_t va = __riscv_vlse32_v_i32m1((const int32_t *)(a + end), neg_stride, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1((const int32_t *)(b + end), neg_stride, vl);
        vint32m1_t diff0 = __riscv_vsub_vv_i32m1(va, vb, vl);

        vbool32_t m_gen = __riscv_vmslt_vx_i32m1_b32(diff0, 0, vl);
        vbool32_t m_prop = __riscv_vmseq_vx_i32m1_b32(diff0, 0, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t g = __riscv_vmerge_vxm_i32m1(vzero, 1, m_gen, vl);
        vint32m1_t p = __riscv_vmerge_vxm_i32m1(vzero, 1, m_prop, vl);

        for (size_t step = 1; step < vl; step <<= 1) {
            vint32m1_t g_shift = __riscv_vslideup_vx_i32m1(vzero, g, step, vl);
            vint32m1_t p_shift = __riscv_vslideup_vx_i32m1(vone, p, step, vl);
            g = __riscv_vor_vv_i32m1(g, __riscv_vand_vv_i32m1(p, g_shift, vl), vl);
            p = __riscv_vand_vv_i32m1(p, p_shift, vl);
        }

        vint32m1_t bo = g;
        if (borrow_in) {
            bo = __riscv_vor_vv_i32m1(g, p, vl);
        }

        vint32m1_t vfill = __riscv_vmv_v_x_i32m1(borrow_in, vl);
        vint32m1_t bin = __riscv_vslideup_vx_i32m1(vfill, bo, (size_t)1, vl);

        vint32m1_t t = __riscv_vsub_vv_i32m1(diff0, bin, vl);
        vint32m1_t out = __riscv_vadd_vv_i32m1(t, __riscv_vmul_vx_i32m1(bo, 10, vl), vl);
        __riscv_vsse32_v_i32m1((int32_t *)(c + end), neg_stride, out, vl);

        vint32m1_t last_vec = __riscv_vslidedown_vx_i32m1(bo, vl - 1, vl);
        borrow_in = (int)__riscv_vmv_x_s_i32m1_i32(last_vec);
        end -= (int)vl;
    }

    c[0] = a[0] - b[0] - borrow_in;
}
