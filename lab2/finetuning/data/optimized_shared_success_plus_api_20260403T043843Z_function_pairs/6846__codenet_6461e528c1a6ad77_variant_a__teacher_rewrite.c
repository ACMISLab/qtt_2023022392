/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6846
 * Dataset record id: teacher::codenet_6461e528c1a6ad77_variant_a::grounded_direct_v1
 * sample_id: codenet_6461e528c1a6ad77_variant_a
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
unsigned long long reduce_stride_square_sum(const unsigned long long *data, int length, int stride, unsigned long long mod_limit, unsigned long long threshold, int *hit_count)
{
    unsigned long long sum = 0ULL;
    int hits = 0;
    int i;

    if (data == 0 || length <= 0 || stride <= 0 || mod_limit == 0ULL) {
        if (hit_count != 0) {
            *hit_count = 0;
        }
        return 0ULL;
    }

    for (i = 0; i < length; i += stride) {
        unsigned long long v = *(data + i);
        unsigned long long sq_mod = (v * v) % mod_limit;

        if (sq_mod >= threshold) {
            sum = (sum + sq_mod) % mod_limit;
            hits++;
        } else {
            unsigned long long adjust = ((unsigned long long)(i + 1) * (v % mod_limit)) % mod_limit;
            sum = (sum + sq_mod + adjust) % mod_limit;
        }
    }

    if (hit_count != 0) {
        *hit_count = hits;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long reduce_stride_square_sum(const unsigned long long *data, int length, int stride,
                                            unsigned long long mod_limit, unsigned long long threshold,
                                            int *hit_count)
{
    if (data == 0 || length <= 0 || stride <= 0 || mod_limit == 0ULL) {
        if (hit_count != 0) {
            *hit_count = 0;
        }
        return 0ULL;
    }

    const size_t len = (size_t)length;
    const size_t stride_elems = (size_t)stride;
    const size_t iters = ((len - 1) / stride_elems) + 1;

    const size_t vl = __riscv_vsetvlmax_e64m1();
    const vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
    const vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, vl);
    const vuint64m1_t vone = __riscv_vmv_v_x_u64m1(1, vl);

    const ptrdiff_t byte_stride = (ptrdiff_t)stride_elems * (ptrdiff_t)sizeof(uint64_t);
    const uint64_t mod = (uint64_t)mod_limit;
    const uint64_t thr = (uint64_t)threshold;

    vuint64m1_t vsum = vzero;
    vuint64m1_t vhits = vzero;

    const size_t vec_iters = (iters / vl) * vl;
    for (size_t iter = 0; iter < vec_iters; iter += vl) {
        const uint64_t *base = (const uint64_t *)(data + iter * stride_elems);
        const vuint64m1_t vv = __riscv_vlse64_v_u64m1(base, byte_stride, vl);

        const vuint64m1_t vsq = __riscv_vmul_vv_u64m1(vv, vv, vl);
        const vuint64m1_t vsq_mod = __riscv_vremu_vx_u64m1(vsq, mod, vl);

        const vbool64_t mhit = __riscv_vmsgeu_vx_u64m1_b64(vsq_mod, thr, vl);
        const vuint64m1_t vhit = __riscv_vmerge_vvm_u64m1(vzero, vone, mhit, vl);
        vhits = __riscv_vadd_vv_u64m1(vhits, vhit, vl);

        const vuint64m1_t viter = __riscv_vadd_vx_u64m1(vid, (uint64_t)iter, vl);
        const vuint64m1_t vi = __riscv_vmul_vx_u64m1(viter, (uint64_t)stride_elems, vl);
        const vuint64m1_t vi1 = __riscv_vadd_vx_u64m1(vi, 1, vl);

        const vuint64m1_t vmodv = __riscv_vremu_vx_u64m1(vv, mod, vl);
        const vuint64m1_t vadj0 = __riscv_vmul_vv_u64m1(vi1, vmodv, vl);
        const vuint64m1_t vadj = __riscv_vremu_vx_u64m1(vadj0, mod, vl);

        const vbool64_t mmiss = __riscv_vmnot_m_b64(mhit, vl);
        const vuint64m1_t vadj_m = __riscv_vmerge_vvm_u64m1(vzero, vadj, mmiss, vl);

        const vuint64m1_t vterm0 = __riscv_vadd_vv_u64m1(vsq_mod, vadj_m, vl);
        const vuint64m1_t vterm = __riscv_vremu_vx_u64m1(vterm0, mod, vl);

        vsum = __riscv_vadd_vv_u64m1(vsum, vterm, vl);
        vsum = __riscv_vremu_vx_u64m1(vsum, mod, vl);
    }

    const vuint64m1_t init = __riscv_vmv_v_x_u64m1(0, 1);
    const vuint64m1_t redsum = __riscv_vredsum_vs_u64m1_u64m1(vsum, init, vl);
    const vuint64m1_t redhits = __riscv_vredsum_vs_u64m1_u64m1(vhits, init, vl);

    unsigned long long sum = (unsigned long long)(__riscv_vmv_x_s_u64m1_u64(redsum) % mod_limit);
    unsigned long long hits = (unsigned long long)__riscv_vmv_x_s_u64m1_u64(redhits);

    for (size_t t = vec_iters; t < iters; ++t) {
        const size_t i = t * stride_elems;
        unsigned long long v = data[i];
        unsigned long long sq_mod = (v * v) % mod_limit;
        if (sq_mod >= threshold) {
            sum = (sum + sq_mod) % mod_limit;
            hits++;
        } else {
            unsigned long long adjust = ((unsigned long long)(i + 1) * (v % mod_limit)) % mod_limit;
            sum = (sum + sq_mod + adjust) % mod_limit;
        }
    }

    if (hit_count != 0) {
        *hit_count = (int)hits;
    }

    return sum;
}
