/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5277
 * Dataset record id: teacher::codenet_d1b0647b9d9a9668_variant_a::grounded_direct_v1
 * sample_id: codenet_d1b0647b9d9a9668_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int stride_prime_bias_reduce(const int *arr, unsigned n, unsigned stride, int bias) {
    if (arr == 0 || n == 0) return 0;
    if (stride == 0) stride = 1;

    int acc = 0;
    for (unsigned i = 0; i < n; i += stride) {
        int v = *(arr + i);
        int is_prime = (v >= 2);

        for (unsigned d = 2; is_prime && (int)d <= v / (int)d; ++d) {
            if (v % (int)d == 0) {
                is_prime = 0;
            }
        }

        if (is_prime) {
            acc += v + bias;
        } else if (i + 1 < n) {
            acc += *(arr + i + 1) - bias;
        } else {
            acc -= bias;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_prime_bias_reduce(const int *arr, unsigned n, unsigned stride, int bias)
{
    if (arr == 0 || n == 0) return 0;
    if (stride == 0) stride = 1;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (unsigned i = 0; i < n; ) {
        size_t remaining = ((size_t)(n - 1u - i) / (size_t)stride) + 1u;
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vint32m1_t vv = __riscv_vlse32_v_i32m1(arr + i, byte_stride, vl);

        vbool32_t mprime = __riscv_vmsgt_vx_i32m1_b32(vv, 1, vl);
        for (int d = 2;; ++d) {
            int dd = d * d;
            vbool32_t m_ge_dd = __riscv_vmsgt_vx_i32m1_b32(vv, dd - 1, vl);
            vbool32_t m_check = __riscv_vmand_mm_b32(mprime, m_ge_dd, vl);
            if (__riscv_vfirst_m_b32(m_check, vl) < 0) {
                break;
            }

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vv, d, vl);
            vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t m_kill = __riscv_vmand_mm_b32(m_check, m_div0, vl);
            mprime = __riscv_vmand_mm_b32(mprime, __riscv_vmnot_m_b32(m_kill, vl), vl);
        }

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vstride = __riscv_vmul_vx_u32m1(vid, stride, vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vstride, i, vl);
        vbool32_t m_has_next = __riscv_vmsltu_vx_u32m1_b32(vidx, n - 1u, vl);

        vint32m1_t vnext = __riscv_vlse32_v_i32m1_m(m_has_next, arr + i + 1u, byte_stride, vl);

        vint32m1_t vprime_contrib = __riscv_vadd_vx_i32m1(vv, bias, vl);
        vint32m1_t vnext_contrib = __riscv_vsub_vx_i32m1(vnext, bias, vl);
        vint32m1_t vnegbias = __riscv_vmv_v_x_i32m1(-bias, vl);

        vint32m1_t vnonprime = __riscv_vmerge_vvm_i32m1(vnegbias, vnext_contrib, m_has_next, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vnonprime, vprime_contrib, mprime, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vl);

        i += (unsigned)(vl * (size_t)stride);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
