/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4827
 * Dataset record id: teacher::codenet_bc61a039e5adb819_variant_a::grounded_direct_v1
 * sample_id: codenet_bc61a039e5adb819_variant_a
 * split: train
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
int strided_parity_accumulate(const int *arr, int n, int stride, int gate) {
    const int mod = 1000000007;
    long long even_count = 1;
    long long odd_count = 0;
    long long prefix = 0;
    long long score = 0;
    int step = stride > 0 ? stride : 1;

    for (int i = 0; i < n; i += step) {
        int x = *(arr + i);
        if (x > gate) {
            prefix += (long long)(x - gate);
        } else if (x < -gate) {
            prefix += (long long)(x + gate);
        } else {
            prefix += (long long)x;
        }

        if ((prefix & 1LL) == 0) {
            score += odd_count;
            even_count++;
            if (x > 0) {
                score += even_count - 1;
            }
        } else {
            score += even_count;
            odd_count++;
            if (x < 0) {
                score += odd_count;
            }
        }

        if (score >= mod || score <= -mod) {
            score %= mod;
        }
    }

    score %= mod;
    if (score < 0) {
        score += mod;
    }
    return (int)score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_parity_accumulate(const int *arr, int n, int stride, int gate)
{
    const int mod = 1000000007;
    int step = stride > 0 ? stride : 1;
    if (n <= 0) {
        return 0;
    }

    const long byte_stride = (long)step * (long)sizeof(int);
    const int count = (int)(((long long)n + (long long)step - 1) / (long long)step);
    if (count <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    const vuint32m1_t vid_u32 = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    long long even_base = 1;
    long long odd_base = 0;
    int parity_base = 0;

    const int neg_gate = (gate == (-2147483647 - 1)) ? gate : -gate;

    for (int k = 0; k < count; k += (int)vlmax) {
        const size_t remaining = (size_t)(count - k);
        const vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid_u32, (uint32_t)remaining, vlmax);

        const int32_t *base = (const int32_t *)(arr + (long long)k * (long long)step);
        const vint32m1_t vx = __riscv_vlse32_v_i32m1_m(active, base, byte_stride, vlmax);

        const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vx, gate, vlmax);
        const vbool32_t m_lt_raw = __riscv_vmslt_vx_i32m1_b32(vx, neg_gate, vlmax);
        const vbool32_t m_not_gt = __riscv_vmnot_m_b32(m_gt, vlmax);
        const vbool32_t m_lt = __riscv_vmand_mm_b32(m_lt_raw, m_not_gt, vlmax);

        const vint32m1_t v_minus_gate = __riscv_vsub_vx_i32m1(vx, gate, vlmax);
        const vint32m1_t v_plus_gate = __riscv_vadd_vx_i32m1(vx, gate, vlmax);

        vint32m1_t vdelta = __riscv_vmerge_vvm_i32m1(vx, v_minus_gate, m_gt, vlmax);
        vdelta = __riscv_vmerge_vvm_i32m1(vdelta, v_plus_gate, m_lt, vlmax);

        const vint32m1_t vbit = __riscv_vand_vx_i32m1(vdelta, 1, vlmax);

        vint32m1_t vpar = vbit;
        for (size_t off = 1; off < vlmax; off <<= 1) {
            const vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero32, vpar, off, vlmax);
            vpar = __riscv_vxor_vv_i32m1(vpar, shifted, vlmax);
        }
        if (parity_base) {
            vpar = __riscv_vxor_vx_i32m1(vpar, 1, vlmax);
        }

        const vint32m1_t vodd01 = vpar;
        vint32m1_t vodd_scan = vodd01;
        for (size_t off = 1; off < vlmax; off <<= 1) {
            const vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero32, vodd_scan, off, vlmax);
            vodd_scan = __riscv_vadd_vv_i32m1(vodd_scan, shifted, vlmax);
        }
        const vint32m1_t vodd_before = __riscv_vsub_vv_i32m1(vodd_scan, vodd01, vlmax);

        const vint32m1_t vid_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vid_u32);
        const vint32m1_t veven_before = __riscv_vsub_vv_i32m1(vid_i32, vodd_before, vlmax);

        vint64m2_t vodd_before64 = __riscv_vsext_vf2_i64m2(vodd_before, vlmax);
        vodd_before64 = __riscv_vadd_vx_i64m2(vodd_before64, odd_base, vlmax);
        vint64m2_t veven_before64 = __riscv_vsext_vf2_i64m2(veven_before, vlmax);
        veven_before64 = __riscv_vadd_vx_i64m2(veven_before64, even_base, vlmax);

        const vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vpar, 0, vlmax);
        const vint64m2_t vbase = __riscv_vmerge_vvm_i64m2(veven_before64, vodd_before64, m_even, vlmax);

        const vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vx, 0, vlmax);
        const vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vlmax);
        const vbool32_t m_even_pos = __riscv_vmand_mm_b32(m_even, m_pos, vlmax);
        const vbool32_t m_odd_neg = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(m_even, vlmax), m_neg, vlmax);

        const vint64m2_t vsign_even = __riscv_vmerge_vvm_i64m2(vzero64, veven_before64, m_even_pos, vlmax);
        const vint64m2_t vodd_plus1 = __riscv_vadd_vx_i64m2(vodd_before64, 1, vlmax);
        const vint64m2_t vsign_odd = __riscv_vmerge_vvm_i64m2(vzero64, vodd_plus1, m_odd_neg, vlmax);
        const vint64m2_t vsign = __riscv_vadd_vv_i64m2(vsign_even, vsign_odd, vlmax);

        const vint64m2_t vcontrib = __riscv_vadd_vv_i64m2(vbase, vsign, vlmax);
        vacc = __riscv_vadd_vv_i64m2_m(active, vacc, vcontrib, vlmax);

        const size_t block_len = remaining < vlmax ? remaining : vlmax;
        const vint32m1_t vpar_last = __riscv_vslidedown_vx_i32m1(vpar, block_len - 1, vlmax);
        parity_base = __riscv_vmv_x_s_i32m1_i32(vpar_last) & 1;

        const vint32m1_t vodd_last = __riscv_vslidedown_vx_i32m1(vodd_scan, block_len - 1, vlmax);
        const int odd_count_block = __riscv_vmv_x_s_i32m1_i32(vodd_last);
        odd_base += (long long)odd_count_block;
        even_base += (long long)block_len - (long long)odd_count_block;
    }

    const vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vlmax);
    long long score = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);

    score %= (long long)mod;
    if (score < 0) {
        score += (long long)mod;
    }
    return (int)score;
}
