/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7320
 * Dataset record id: teacher::codenet_f1d90328bb824a91_variant_a::grounded_direct_v1
 * sample_id: codenet_f1d90328bb824a91_variant_a
 * split: test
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
int find_with_stride_and_reduce(const int *data, int length, int stride, int target, long long *diff_sum) {
    if (diff_sum) {
        *diff_sum = 0;
    }
    if (data == 0 || length <= 0 || stride <= 0) {
        return -1;
    }

    long long acc = 0;
    int found_index = -1;

    for (int i = 0; i < length; ++i) {
        int value = data[i * stride];
        int delta = value - target;
        acc += (delta >= 0) ? delta : -delta;

        if (found_index < 0 && value == target) {
            found_index = i;
        }
    }

    if (diff_sum) {
        *diff_sum = acc;
    }
    return found_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_with_stride_and_reduce(const int *data, int length, int stride, int target, long long *diff_sum)
{
    if (diff_sum) {
        *diff_sum = 0;
    }
    if (data == 0 || length <= 0 || stride <= 0) {
        return -1;
    }

    int found_index = -1;

    long byte_stride = (long)stride * (long)sizeof(int);

    unsigned long vlmax = (unsigned long)__riscv_vsetvl_e32m1((unsigned long)length);
    vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0, vlmax);

    for (int i = 0; i < length;) {
        unsigned long vl = (unsigned long)__riscv_vsetvl_e32m1((unsigned long)(length - i));

        const int *base = data + (long)i * (long)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, (long)byte_stride, vl);

        vint32m1_t d = __riscv_vsub_vx_i32m1(v, target, vl);
        vbool32_t negm = __riscv_vmslt_vx_i32m1_b32(d, 0, vl);
        vint32m1_t nd = __riscv_vneg_v_i32m1(d, vl);
        vint32m1_t ad = __riscv_vmerge_vvm_i32m1(d, nd, negm, vl);

        vuint32m1_t uad = __riscv_vreinterpret_v_i32m1_u32m1(ad);
        vuint64m2_t wad = __riscv_vwaddu_vx_u64m2(uad, 0, vl);
        vacc = __riscv_vadd_vv_u64m2(vacc, wad, vl);

        if (found_index < 0) {
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, target, vl);
            long first = __riscv_vfirst_m_b32(meq, vl);
            if (first >= 0) {
                found_index = i + (int)first;
            }
        }

        i += (int)vl;
    }

    if (diff_sum) {
        unsigned long vlr = (unsigned long)__riscv_vsetvl_e64m2(vlmax);
        vuint64m1_t red = __riscv_vredsum_vs_u64m2_u64m1(vacc, __riscv_vmv_s_x_u64m1(0, vlr), vlr);
        unsigned long long acc = __riscv_vmv_x_s_u64m1_u64(red);
        *diff_sum = (long long)acc;
    }
    return found_index;
}
