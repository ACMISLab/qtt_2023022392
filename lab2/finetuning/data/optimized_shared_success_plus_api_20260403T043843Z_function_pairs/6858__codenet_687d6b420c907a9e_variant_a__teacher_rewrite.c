/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6858
 * Dataset record id: teacher::codenet_687d6b420c907a9e_variant_a::grounded_direct_v1
 * sample_id: codenet_687d6b420c907a9e_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int scan_reduce_until_zero(const int *data, int n, int stride, int limit, int *hit_count)
{
    if (data == 0 || hit_count == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int sum = 0;
    int hits = 0;

    while (idx < n && data[idx] != 0) {
        int v = data[idx];
        if (v > limit) {
            sum += limit;
            hits++;
        } else if (v < -limit) {
            sum -= limit;
            hits++;
        } else {
            sum += v;
        }
        idx += stride;
    }

    *hit_count = hits;
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scan_reduce_until_zero(const int *data, int n, int stride, int limit, int *hit_count)
{
    if (data == 0 || hit_count == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const int neg_limit = -limit;
    const int count = (n + stride - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vhits = __riscv_vmv_v_x_i32m1(0, vlmax);

    int j = 0;
    while (j < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));
        const int *ptr = data + (ptrdiff_t)j * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(ptr, byte_stride, vl);

        vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
        long first_zero = __riscv_vfirst_m_b32(m_zero, vl);
        if (first_zero >= 0) {
            vl = (size_t)first_zero;
        }

        if (vl) {
            vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(v, limit, vl);
            vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(v, neg_limit, vl);
            vbool32_t m_hit = __riscv_vmor_mm_b32(m_hi, m_lo, vl);

            vint32m1_t vclamp = __riscv_vmin_vx_i32m1(v, limit, vl);
            vclamp = __riscv_vmax_vx_i32m1(vclamp, neg_limit, vl);

            vsum = __riscv_vadd_vv_i32m1(vsum, vclamp, vl);
            vhits = __riscv_vadd_vx_i32m1_m(m_hit, vhits, 1, vl);
        }

        if (first_zero >= 0) {
            break;
        }
        j += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t sumv = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    vint32m1_t hitsv = __riscv_vredsum_vs_i32m1_i32m1(vhits, vzero, vlmax);

    *hit_count = __riscv_vmv_x_s_i32m1_i32(hitsv);
    return __riscv_vmv_x_s_i32m1_i32(sumv);
}
