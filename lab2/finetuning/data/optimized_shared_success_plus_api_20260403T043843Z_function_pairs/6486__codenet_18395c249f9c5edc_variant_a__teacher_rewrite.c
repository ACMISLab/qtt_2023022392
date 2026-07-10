/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6486
 * Dataset record id: teacher::codenet_18395c249f9c5edc_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_18395c249f9c5edc_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_fp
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
double average_capped_wait_stride(const int *turnaround, const int *burst, const int *penalty, int n, int stride, int cap)
{
    int i = 0;
    int samples = 0;
    long long total = 0;

    if (n <= 0 || stride <= 0 || turnaround == 0 || burst == 0) {
        return 0.0;
    }

    while (i < n) {
        int wait = turnaround[i] - burst[i];

        if (wait < 0) {
            wait = 0;
        }

        if (penalty != 0 && penalty[i] > 0) {
            wait += penalty[i];
        }

        if (cap > 0 && wait > cap) {
            wait = cap;
        }

        total += wait;
        samples += 1;
        i += stride;
    }

    return samples > 0 ? (double)total / (double)samples : 0.0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double average_capped_wait_stride(const int *turnaround, const int *burst, const int *penalty, int n, int stride, int cap)
{
    if (n <= 0 || stride <= 0 || turnaround == 0 || burst == 0) {
        return 0.0;
    }

    int sample_count = ((n - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)sample_count);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int processed = 0; processed < sample_count; processed += (int)vlmax) {
        int remaining = sample_count - processed;
        int chunk = (int)vlmax;
        if (chunk > remaining) {
            chunk = remaining;
        }

        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)chunk, vlmax);

        const int32_t *ta_base = (const int32_t *)(turnaround + (ptrdiff_t)processed * (ptrdiff_t)stride);
        const int32_t *bu_base = (const int32_t *)(burst + (ptrdiff_t)processed * (ptrdiff_t)stride);
        vint32m1_t vta = __riscv_vlse32_v_i32m1_m(m, ta_base, byte_stride, vlmax);
        vint32m1_t vbu = __riscv_vlse32_v_i32m1_m(m, bu_base, byte_stride, vlmax);
        vta = __riscv_vmerge_vvm_i32m1(vzero32, vta, m, vlmax);
        vbu = __riscv_vmerge_vvm_i32m1(vzero32, vbu, m, vlmax);

        vint32m1_t vwait = __riscv_vsub_vv_i32m1(vta, vbu, vlmax);
        vwait = __riscv_vmax_vx_i32m1(vwait, 0, vlmax);

        if (penalty) {
            const int32_t *pe_base = (const int32_t *)(penalty + (ptrdiff_t)processed * (ptrdiff_t)stride);
            vint32m1_t vpe = __riscv_vlse32_v_i32m1_m(m, pe_base, byte_stride, vlmax);
            vpe = __riscv_vmerge_vvm_i32m1(vzero32, vpe, m, vlmax);
            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vpe, 0, vlmax);
            vwait = __riscv_vadd_vv_i32m1_m(mpos, vwait, vpe, vlmax);
        }

        if (cap > 0) {
            vwait = __riscv_vmin_vx_i32m1(vwait, cap, vlmax);
        }

        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(vwait, 0, vlmax);
        vacc = __riscv_vadd_vv_i64m2(vacc, v64, vlmax);
    }

    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    long long total = (long long)__riscv_vmv_x_s_i64m1_i64(red);

    return sample_count > 0 ? (double)total / (double)sample_count : 0.0;
}
