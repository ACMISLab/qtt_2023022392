/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3894
 * Dataset record id: teacher::codenet_94ec7617ba38ee1d_variant_a::grounded_direct_v1
 * sample_id: codenet_94ec7617ba38ee1d_variant_a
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
int stride_lcm_threshold_reduce(const int *arr_a, const int *arr_b, int n, int stride_a, int stride_b, int max_rounds, int threshold, int *flags) {
    int i = 0;
    int total = 0;

    while (i < n) {
        int base_a = *(arr_a + i * stride_a);
        int base_b = *(arr_b + i * stride_b);

        if (base_a <= 0 || base_b <= 0) {
            flags[i] = 0;
            i++;
            continue;
        }

        int run_a = base_a;
        int run_b = base_b;
        int rounds = 0;

        while (run_a != run_b && rounds < max_rounds) {
            if (run_a < run_b) {
                run_a += base_a;
            } else {
                run_b += base_b;
            }
            rounds++;
        }

        if (run_a == run_b) {
            if (run_a >= threshold) {
                flags[i] = 1;
                total += run_a;
            } else {
                flags[i] = -1;
            }
        } else {
            flags[i] = 0;
        }

        i++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_lcm_threshold_reduce(const int *arr_a, const int *arr_b, int n, int stride_a, int stride_b, int max_rounds, int threshold, int *flags)
{
    const ptrdiff_t byte_stride_a = (ptrdiff_t)stride_a * (ptrdiff_t)sizeof(int32_t);
    const ptrdiff_t byte_stride_b = (ptrdiff_t)stride_b * (ptrdiff_t)sizeof(int32_t);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    const vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vlmax);

    vint32m1_t vacc = vzero;

    for (int i = 0; i < n; i += (int)vlmax) {
        const size_t rem = (size_t)(n - i);
        const size_t chunk = (rem < vlmax) ? rem : vlmax;
        const vbool32_t mactive = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)chunk, vlmax);

        const int32_t *base_a = (const int32_t *)(arr_a + (ptrdiff_t)i * (ptrdiff_t)stride_a);
        const int32_t *base_b = (const int32_t *)(arr_b + (ptrdiff_t)i * (ptrdiff_t)stride_b);
        vint32m1_t vbase_a = __riscv_vlse32_v_i32m1_m(mactive, base_a, byte_stride_a, vlmax);
        vint32m1_t vbase_b = __riscv_vlse32_v_i32m1_m(mactive, base_b, byte_stride_b, vlmax);
        vbase_a = __riscv_vmerge_vvm_i32m1(vzero, vbase_a, mactive, vlmax);
        vbase_b = __riscv_vmerge_vvm_i32m1(vzero, vbase_b, mactive, vlmax);

        const vbool32_t ma_pos = __riscv_vmsgt_vx_i32m1_b32(vbase_a, 0, vlmax);
        const vbool32_t mb_pos = __riscv_vmsgt_vx_i32m1_b32(vbase_b, 0, vlmax);
        const vbool32_t mpos = __riscv_vmand_mm_b32(mactive, __riscv_vmand_mm_b32(ma_pos, mb_pos, vlmax), vlmax);

        vint32m1_t vrun_a = vbase_a;
        vint32m1_t vrun_b = vbase_b;

        for (int round = 0; round < max_rounds; ++round) {
            const vbool32_t mneq = __riscv_vmand_mm_b32(mpos, __riscv_vmsne_vv_i32m1_b32(vrun_a, vrun_b, vlmax), vlmax);
            if (__riscv_vcpop_m_b32(mneq, vlmax) == 0) {
                break;
            }

            const vbool32_t mlt = __riscv_vmand_mm_b32(mneq, __riscv_vmslt_vv_i32m1_b32(vrun_a, vrun_b, vlmax), vlmax);
            const vbool32_t mgt = __riscv_vmand_mm_b32(mneq, __riscv_vmnot_m_b32(mlt, vlmax), vlmax);

            const vint32m1_t vrun_a_next = __riscv_vadd_vv_i32m1(vrun_a, vbase_a, vlmax);
            const vint32m1_t vrun_b_next = __riscv_vadd_vv_i32m1(vrun_b, vbase_b, vlmax);
            vrun_a = __riscv_vmerge_vvm_i32m1(vrun_a, vrun_a_next, mlt, vlmax);
            vrun_b = __riscv_vmerge_vvm_i32m1(vrun_b, vrun_b_next, mgt, vlmax);
        }

        const vbool32_t meq = __riscv_vmand_mm_b32(mpos, __riscv_vmseq_vv_i32m1_b32(vrun_a, vrun_b, vlmax), vlmax);
        const vbool32_t mge_thr = __riscv_vmand_mm_b32(meq, __riscv_vmsge_vx_i32m1_b32(vrun_a, threshold, vlmax), vlmax);
        const vbool32_t mlt_thr = __riscv_vmand_mm_b32(meq, __riscv_vmnot_m_b32(mge_thr, vlmax), vlmax);

        vint32m1_t vflags = vzero;
        vflags = __riscv_vmerge_vvm_i32m1(vflags, vneg1, mlt_thr, vlmax);
        vflags = __riscv_vmerge_vvm_i32m1(vflags, vone, mge_thr, vlmax);

        __riscv_vse32_v_i32m1_m(mactive, (int32_t *)(flags + i), vflags, vlmax);

        const vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vrun_a, mge_thr, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vadd, vlmax);
    }

    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
