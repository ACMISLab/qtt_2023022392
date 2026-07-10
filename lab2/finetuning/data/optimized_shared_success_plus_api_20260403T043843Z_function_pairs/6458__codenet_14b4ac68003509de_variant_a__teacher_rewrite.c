/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6458
 * Dataset record id: teacher::codenet_14b4ac68003509de_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_14b4ac68003509de_variant_a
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
long long reduce_strided_conditional(const int *arr, int n, int stride, int pivot)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long sum = 0;
    long long gain = 1;
    int i = 0;

    while (i < n) {
        int v = *(arr + i * stride);
        if (v > pivot) {
            sum += (long long)(v - pivot) * gain;
            gain += 1;
        } else {
            sum -= (long long)(pivot - v);
            if (gain > 1) {
                gain -= 1;
            }
        }
        i++;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_strided_conditional(const int *arr, int n, int stride, int pivot)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int h0 = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
    int i = 0;

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vv = __riscv_vlse32_v_i32m1(arr + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vv, pivot, vl);

        vint32m1_t diff = __riscv_vsub_vx_i32m1(vv, pivot, vl);

        vint32m1_t s = __riscv_vmv_v_x_i32m1(-1, vl);
        s = __riscv_vmerge_vxm_i32m1(s, 1, mpos, vl);

        vint32m1_t p = s;
        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t sh = __riscv_vslideup_vx_i32m1(vzero32, p, off, vl);
            p = __riscv_vadd_vv_i32m1(p, sh, vl);
        }

        vint32m1_t e = __riscv_vsub_vv_i32m1(p, s, vl);
        vint32m1_t y = __riscv_vadd_vx_i32m1(e, h0, vl);

        vint32m1_t m = y;
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t sh = __riscv_vslideup_vx_i32m1(m, m, off, vl);
            m = __riscv_vmin_vv_i32m1(m, sh, vl);
        }

        vint32m1_t mneg = __riscv_vmin_vv_i32m1(m, vzero32, vl);
        vint32m1_t h = __riscv_vsub_vv_i32m1(y, mneg, vl);
        vint32m1_t gain = __riscv_vadd_vx_i32m1(h, 1, vl);

        vint64m2_t neg64 = __riscv_vwmul_vx_i64m2(diff, 1, vl);
        vint64m2_t pos64 = __riscv_vwmul_vv_i64m2(diff, gain, vl);
        vint64m2_t contrib = __riscv_vmerge_vvm_i64m2(neg64, pos64, mpos, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, contrib, vl);

        vint32m1_t plastv = __riscv_vslidedown_vx_i32m1(p, (size_t)(vl - 1), vl);
        vint32m1_t mlastv = __riscv_vslidedown_vx_i32m1(m, (size_t)(vl - 1), vl);
        int plast = __riscv_vmv_x_s_i32m1_i32(plastv);
        int mlast = __riscv_vmv_x_s_i32m1_i32(mlastv);

        int y_end = h0 + plast;
        int m_end = mlast;
        if (y_end < m_end) {
            m_end = y_end;
        }
        if (m_end > 0) {
            m_end = 0;
        }
        h0 = y_end - m_end;

        i += (int)vl;
    }

    __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(red);
}
