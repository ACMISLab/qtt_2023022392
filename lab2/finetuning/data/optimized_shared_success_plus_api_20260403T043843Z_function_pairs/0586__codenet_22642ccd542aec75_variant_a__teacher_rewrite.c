/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0586
 * Dataset record id: teacher::codenet_22642ccd542aec75_variant_a::minimal_main_loop_v1
 * sample_id: codenet_22642ccd542aec75_variant_a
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
int stride_prime_filter_reduce(const int *src, int *dst, int n, int stride) {
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int reduced = 0;

    for (int i = 0; i < n; ++i) {
        dst[i] = 0;
    }

    for (int i = 0; i < n; i += stride) {
        int value = *(src + i);
        int is_prime = (value >= 2);

        for (int d = 2; is_prime && d <= value / d; ++d) {
            if (value % d == 0) {
                is_prime = 0;
            }
        }

        if (is_prime) {
            *(dst + i) = value;
            reduced += value;
        } else if (value > 0) {
            *(dst + i) = -1;
        }
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_prime_filter_reduce(const int *src, int *dst, int n, int stride)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int reduced = 0;

    for (int i = 0; i < n; ) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dst + i, vzero, vl);
        i += (int)vl;
    }

    int count = n / stride;
    if ((n % stride) != 0) {
        count += 1;
    }

    long byte_stride = (long)stride * (long)sizeof(int);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t vs = __riscv_vlse32_v_i32m1(src + i * stride, byte_stride, vl);

        vbool32_t lt2 = __riscv_vmslt_vx_i32m1_b32(vs, 2, vl);
        vbool32_t prime = __riscv_vmnot_m_b32(lt2, vl);

        for (int d = 2; ; ++d) {
            long long dd_ll = (long long)d * (long long)d;
            if (dd_ll > 2147483647LL) {
                break;
            }
            int dd = (int)dd_ll;

            vbool32_t ltdd = __riscv_vmslt_vx_i32m1_b32(vs, dd, vl);
            vbool32_t ge_dd = __riscv_vmnot_m_b32(ltdd, vl);
            vbool32_t need = __riscv_vmand_mm_b32(prime, ge_dd, vl);
            if (__riscv_vcpop_m_b32(need, vl) == 0) {
                break;
            }

            vint32m1_t rem = __riscv_vrem_vx_i32m1(vs, d, vl);
            vbool32_t div0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
            vbool32_t composite = __riscv_vmand_mm_b32(need, div0, vl);
            prime = __riscv_vmand_mm_b32(prime, __riscv_vmnot_m_b32(composite, vl), vl);
        }

        vint32m1_t vprime = __riscv_vmv_v_x_i32m1(0, vl);
        vprime = __riscv_vadd_vv_i32m1_m(prime, vprime, vs, vl);
        vint64m2_t vprime64 = __riscv_vwmul_vx_i64m2(vprime, 1, vl);

        vint64m1_t acc0 = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t partial = __riscv_vredsum_vs_i64m2_i64m1(vprime64, acc0, vl);
        reduced += (int)__riscv_vmv_x_s_i64m1_i64(partial);

        vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
        vbool32_t lt1 = __riscv_vmslt_vx_i32m1_b32(vs, 1, vl);
        vbool32_t pos = __riscv_vmnot_m_b32(lt1, vl);
        vbool32_t nonprime_pos =
            __riscv_vmand_mm_b32(pos, __riscv_vmnot_m_b32(prime, vl), vl);

        vout = __riscv_vadd_vx_i32m1_m(nonprime_pos, vout, -1, vl);
        vout = __riscv_vadd_vv_i32m1_m(prime, vout, vs, vl);

        __riscv_vsse32_v_i32m1(dst + i * stride, byte_stride, vout, vl);
        i += (int)vl;
    }

    return reduced;
}
