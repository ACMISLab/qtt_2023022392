/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2318
 * Dataset record id: teacher::codenet_54247045380c53da_variant_a::grounded_direct_v1
 * sample_id: codenet_54247045380c53da_variant_a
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
int strided_threshold_blend(const int *x, const int *y, int *out, int n, int stride, int gate)
{
    int reduced = 0;
    if (stride < 1) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        int pos = i * stride;
        int v = x[pos] - y[i];
        if (v > gate) {
            out[pos] = v;
        } else if (v < -gate) {
            out[pos] = -gate;
        } else {
            out[pos] = 0;
        }
        reduced += out[pos];
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_threshold_blend(const int *x, const int *y, int *out, int n, int stride, int gate)
{
    if (n <= 0) {
        return 0;
    }

    if (stride < 1) {
        stride = 1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int32_t *xptr = (const int32_t *)x;
    const int32_t *yptr = (const int32_t *)y;
    int32_t *outptr = (int32_t *)out;

    const int neg_gate = -gate;
    size_t i = 0;
    const size_t n_u = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e32m1(n_u);

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    while (i < n_u) {
        size_t vl = __riscv_vsetvl_e32m1(n_u - i);

        vint32m1_t vx = __riscv_vlse32_v_i32m1(xptr, byte_stride, vl);
        vint32m1_t vy = __riscv_vle32_v_i32m1(yptr, vl);
        vint32m1_t vv = __riscv_vsub_vv_i32m1(vx, vy, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vv, gate, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vv, neg_gate, vl);

        vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
        vout = __riscv_vadd_vx_i32m1_m(m_lt, vout, neg_gate, vl);
        vout = __riscv_vadd_vv_i32m1_m(m_gt, vout, vv, vl);

        __riscv_vsse32_v_i32m1(outptr, byte_stride, vout, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vout, vl);

        xptr += (ptrdiff_t)vl * stride;
        yptr += vl;
        outptr += (ptrdiff_t)vl * stride;
        i += vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);

    int32_t reduced;
    __riscv_vse32_v_i32m1(&reduced, vred, 1);
    return (int)reduced;
}
