/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2217
 * Dataset record id: teacher::codenet_50804a624d97f1a0_variant_a::grounded_direct_v1
 * sample_id: codenet_50804a624d97f1a0_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
long integrate_samples(const long *arr, long n, long x_begin, long x_end, long delta) {
    long result = 0;
    if (arr == 0 || delta <= 0 || x_begin < 0) {
        return 0;
    }
    if (x_end > n) {
        x_end = n;
    }
    for (long x = x_begin; x < x_end; x += delta) {
        long v = *(arr + x);
        if (v > 0) {
            result += v * delta;
        } else {
            result += v;
        }
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long integrate_samples(const long *arr, long n, long x_begin, long x_end, long delta)
{
    if (arr == 0 || delta <= 0 || x_begin < 0) {
        return 0;
    }
    if (x_end > n) {
        x_end = n;
    }
    if (x_begin >= x_end) {
        return 0;
    }

    long span = x_end - x_begin;
    long count = (span + delta - 1) / delta;
    if (count <= 0) {
        return 0;
    }

    ptrdiff_t stride_bytes = (ptrdiff_t)delta * (ptrdiff_t)sizeof(long);
    const long *p0 = arr + x_begin;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vacc = vzero;

    for (long done = 0; done < count; done += (long)vlmax) {
        size_t remaining = (size_t)(count - done);
        vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, remaining, vlmax);
        const long *p = p0 + done * delta;
        vint64m1_t v = __riscv_vlse64_v_i64m1_m(m, (const int64_t *)p, stride_bytes, vlmax);
        vbool64_t pos = __riscv_vmsgt_vx_i64m1_b64(v, 0, vlmax);
        v = __riscv_vmul_vx_i64m1_m(pos, v, delta, vlmax);
        vacc = __riscv_vadd_vv_i64m1_m(m, vacc, v, vlmax);
    }

    vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
    return (long)__riscv_vmv_x_s_i64m1_i64(vsum);
}
