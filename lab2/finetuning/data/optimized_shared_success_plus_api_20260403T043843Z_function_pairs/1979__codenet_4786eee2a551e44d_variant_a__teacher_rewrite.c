/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1979
 * Dataset record id: teacher::codenet_4786eee2a551e44d_variant_a::grounded_direct_v1
 * sample_id: codenet_4786eee2a551e44d_variant_a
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
int periodic_change_score(const int *src, int n, int stride, int cutoff, int *flag, int *prefix) {
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        flag[i] = 0;
        prefix[i] = 0;
    }

    int hits = 0;
    for (int lane = 0; lane < stride && lane < n; ++lane) {
        int run = 0;
        for (int idx = lane + stride; idx < n; idx += stride) {
            const int *curr_ptr = src + idx;
            const int *prev_ptr = src + idx - stride;
            int delta = *curr_ptr - *prev_ptr;
            if (delta < 0) {
                delta = -delta;
            }

            run += delta;
            prefix[idx] = run;

            if (run >= cutoff) {
                flag[idx] = 1;
                run -= cutoff;
                ++hits;
            } else {
                flag[idx] = -1;
            }
        }
    }

    int score = 0;
    for (int i = 0; i < n; ++i) {
        if (flag[i] == 1) {
            int prev = (i >= stride) ? prefix[i - stride] : 0;
            score += prefix[i] - prev;
        }
    }

    return score + hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int periodic_change_score(const int *src, int n, int stride, int cutoff, int *flag, int *prefix)
{
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    int lane_count = (stride < n) ? stride : n;
    int hits = 0;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(flag + i), vz, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prefix + i), vz, vl);
        i += (int)vl;
    }

    int run_state[lane_count];
    for (int lane = 0; lane < lane_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(lane_count - lane));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(run_state + lane), vz, vl);
        lane += (int)vl;
    }

    for (int base = stride; base < n; base += stride) {
        int active = n - base;
        if (active > lane_count) {
            active = lane_count;
        }

        for (int off = 0; off < active; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(active - off));

            const int *curr_ptr = src + base + off;
            const int *prev_ptr = curr_ptr - stride;

            vint32m1_t vcurr = __riscv_vle32_v_i32m1((const int32_t *)curr_ptr, vl);
            vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)prev_ptr, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcurr, vprev, vl);
            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
            vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);

            vint32m1_t vrun = __riscv_vle32_v_i32m1((const int32_t *)(run_state + off), vl);
            vint32m1_t vrun_sum = __riscv_vadd_vv_i32m1(vrun, vdiff, vl);

            __riscv_vse32_v_i32m1((int32_t *)(prefix + base + off), vrun_sum, vl);

            vbool32_t m_cut = __riscv_vmsge_vx_i32m1_b32(vrun_sum, cutoff, vl);
            hits += (int)__riscv_vcpop_m_b32(m_cut, vl);

            vint32m1_t vminus1 = __riscv_vmv_v_x_i32m1(-1, vl);
            vint32m1_t vflag = __riscv_vmerge_vxm_i32m1(vminus1, 1, m_cut, vl);
            __riscv_vse32_v_i32m1((int32_t *)(flag + base + off), vflag, vl);

            vint32m1_t vcut = __riscv_vmv_v_x_i32m1(cutoff, vl);
            vint32m1_t vrun_sub = __riscv_vsub_vv_i32m1(vrun_sum, vcut, vl);
            vint32m1_t vrun_next = __riscv_vmerge_vvm_i32m1(vrun_sum, vrun_sub, m_cut, vl);
            __riscv_vse32_v_i32m1((int32_t *)(run_state + off), vrun_next, vl);

            off += (int)vl;
        }
    }

    int score = 0;
    if (stride < n) {
        const int start = stride;
        const int count = n - start;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = start; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

            vint32m1_t vflag = __riscv_vle32_v_i32m1((const int32_t *)(flag + i), vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vflag, 1, vl);

            vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(prefix + i), vl);
            vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(prefix + i - stride), vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vp, vprev, vl);

            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, vdiff, m, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

            i += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
        score = (int)__riscv_vmv_x_s_i32m1_i32(red);
    }

    return score + hits;
}
