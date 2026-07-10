/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1409
 * Dataset record id: teacher::codenet_32a99940b686193a_variant_a::grounded_direct_v1
 * sample_id: codenet_32a99940b686193a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_retry_fission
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
int sum_divisor_counts_stride(const int *arr, int len, int stride) {
    if (arr == 0 || len <= 0) return 0;
    if (stride <= 0) stride = 1;

    int idx = 0;
    int total = 0;

    while (idx < len) {
        int n = arr[idx];
        if (n < 0) n = -n;

        if (n == 0) {
            idx += stride;
            continue;
        }

        int number_of_divisors = 1;
        int i = 2;

        while ((long long)i * (long long)i <= (long long)n) {
            int prime_exponent = 0;
            while (n % i == 0) {
                prime_exponent++;
                n /= i;
            }
            if (prime_exponent > 0) {
                number_of_divisors *= (prime_exponent + 1);
            }
            i++;
        }

        if (n > 1) {
            number_of_divisors *= 2;
        }

        total += number_of_divisors;
        idx += stride;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_divisor_counts_stride(const int *arr, int len, int stride)
{
    if (arr == 0 || len <= 0) return 0;
    if (stride <= 0) stride = 1;

    int max_n = 0;
    for (int idx = 0; idx < len; idx += stride) {
        int n = arr[idx];
        if (n < 0) n = -n;
        if (n > max_n) max_n = n;
    }
    int limit = (int)sqrt((double)max_n);

    const int32_t *base = (const int32_t *)arr;
    int64_t count64 = ((int64_t)len + (int64_t)stride - 1) / (int64_t)stride;
    if (count64 <= 0) return 0;
    int count = (int)count64;

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int step = 0; step < count; step += (int)vlmax) {
        int remaining = count - step;
        vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        const int32_t *ptr = base + (ptrdiff_t)step * (ptrdiff_t)stride;
        vint32m1_t vn = __riscv_vlse32_v_i32m1_m(m_valid, ptr, byte_stride, vlmax);
        vn = __riscv_vmerge_vvm_i32m1(vzero, vn, m_valid, vlmax);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vn, 0, vlmax);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vn, vlmax);
        vn = __riscv_vmerge_vvm_i32m1(vn, vneg, m_neg, vlmax);

        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vn, 0, vlmax);
        vint32m1_t vdivs = __riscv_vmerge_vvm_i32m1(vzero, vone, m_nz, vlmax);

        if (limit >= 2) {
            for (int i = 2; i <= limit; i += (i == 2) ? 1 : 2) {
                vint32m1_t vexp = __riscv_vmv_v_x_i32m1(0, vlmax);

                vint32m1_t vrem = __riscv_vrem_vx_i32m1(vn, i, vlmax);
                vbool32_t m_div = __riscv_vmand_mm_b32(m_nz, __riscv_vmseq_vx_i32m1_b32(vrem, 0, vlmax), vlmax);

                while (__riscv_vfirst_m_b32(m_div, vlmax) >= 0) {
                    vint32m1_t vq = __riscv_vdiv_vx_i32m1(vn, i, vlmax);
                    vn = __riscv_vmerge_vvm_i32m1(vn, vq, m_div, vlmax);

                    vint32m1_t vexp1 = __riscv_vadd_vx_i32m1(vexp, 1, vlmax);
                    vexp = __riscv_vmerge_vvm_i32m1(vexp, vexp1, m_div, vlmax);

                    vrem = __riscv_vrem_vx_i32m1(vn, i, vlmax);
                    m_div = __riscv_vmand_mm_b32(m_nz, __riscv_vmseq_vx_i32m1_b32(vrem, 0, vlmax), vlmax);
                }

                vbool32_t m_exp = __riscv_vmsne_vx_i32m1_b32(vexp, 0, vlmax);
                if (__riscv_vfirst_m_b32(m_exp, vlmax) >= 0) {
                    vint32m1_t vexp1 = __riscv_vadd_vx_i32m1(vexp, 1, vlmax);
                    vint32m1_t vprod = __riscv_vmul_vv_i32m1(vdivs, vexp1, vlmax);
                    vdivs = __riscv_vmerge_vvm_i32m1(vdivs, vprod, m_exp, vlmax);
                }

                if (i == 2) {
                    i = 1;
                }
            }
        }

        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vn, 1, vlmax);
        vbool32_t m_rem = __riscv_vmand_mm_b32(m_nz, m_gt1, vlmax);
        if (__riscv_vfirst_m_b32(m_rem, vlmax) >= 0) {
            vint32m1_t v2 = __riscv_vmul_vx_i32m1(vdivs, 2, vlmax);
            vdivs = __riscv_vmerge_vvm_i32m1(vdivs, v2, m_rem, vlmax);
        }

        vsum = __riscv_vadd_vv_i32m1(vsum, vdivs, vlmax);
    }

    vint32m1_t vsum_red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum_red);
}
