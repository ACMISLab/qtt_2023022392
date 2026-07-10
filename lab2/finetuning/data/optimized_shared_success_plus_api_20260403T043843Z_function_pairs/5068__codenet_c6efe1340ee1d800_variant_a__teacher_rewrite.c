/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5068
 * Dataset record id: teacher::codenet_c6efe1340ee1d800_variant_a::grounded_direct_v1
 * sample_id: codenet_c6efe1340ee1d800_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
unsigned long long reduce_strided_bit_activity(const unsigned int *values, int length, int stride, unsigned int threshold, unsigned int *state, int state_len) {
    if (values == 0 || state == 0 || length <= 0 || stride <= 0 || state_len <= 0) {
        return 0ULL;
    }

    int i = 0;
    unsigned long long total = 0ULL;
    while (i < length) {
        unsigned int v = *(values + i);
        unsigned int bits = 0U;

        while (v != 0U) {
            v &= (v - 1U);
            bits++;
        }

        total += (unsigned long long)bits;

        int slot = (i / stride) % state_len;
        unsigned int cur = *(state + slot);
        if (bits >= threshold) {
            *(state + slot) = cur + bits;
        } else if (cur > 0U) {
            *(state + slot) = cur - 1U;
        }

        i += stride;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long reduce_strided_bit_activity(const unsigned int *values, int length, int stride, unsigned int threshold, unsigned int *state, int state_len)
{
    if (values == 0 || state == 0 || length <= 0 || stride <= 0 || state_len <= 0) {
        return 0ULL;
    }

    {
        uintptr_t v_begin = (uintptr_t)(const void *)values;
        uintptr_t v_end = (uintptr_t)(const void *)(values + (size_t)length);
        uintptr_t s_begin = (uintptr_t)(const void *)state;
        uintptr_t s_end = (uintptr_t)(const void *)(state + (size_t)state_len);
        if (!(v_end <= s_begin || s_end <= v_begin)) {
            int i = 0;
            unsigned long long total_scalar = 0ULL;
            while (i < length) {
                unsigned int bits = (unsigned int)__builtin_popcount(values[i]);

                total_scalar += (unsigned long long)bits;

                {
                    int slot = (i / stride) % state_len;
                    unsigned int cur = state[slot];
                    if (bits >= threshold) {
                        state[slot] = cur + bits;
                    } else if (cur > 0U) {
                        state[slot] = cur - 1U;
                    }
                }

                i += stride;
            }
            return total_scalar;
        }
    }

    int steps = ((length - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(uint32_t);

    const uint32_t *vbase = (const uint32_t *)(const void *)values;
    uint32_t *st = (uint32_t *)(void *)state;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)steps);
    vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0ULL, vlmax);

    const vuint32m1_t m1 = __riscv_vmv_v_x_u32m1(0x55555555u, vlmax);
    const vuint32m1_t m2 = __riscv_vmv_v_x_u32m1(0x33333333u, vlmax);
    const vuint32m1_t m4 = __riscv_vmv_v_x_u32m1(0x0F0F0F0Fu, vlmax);

    int step = 0;
    while (step < steps) {
        int start_slot = step % state_len;
        int room = state_len - start_slot;
        int rem = steps - step;
        size_t want = (size_t)rem;
        if (want > (size_t)room) {
            want = (size_t)room;
        }

        size_t vl = __riscv_vsetvl_e32m1(want);
        const uint32_t *base = vbase + (ptrdiff_t)step * (ptrdiff_t)stride;
        vuint32m1_t v = __riscv_vlse32_v_u32m1(base, byte_stride, vl);

        vuint32m1_t x = v;
        vuint32m1_t t = __riscv_vsrl_vx_u32m1(x, 1, vl);
        t = __riscv_vand_vv_u32m1(t, m1, vl);
        x = __riscv_vsub_vv_u32m1(x, t, vl);

        vuint32m1_t a = __riscv_vand_vv_u32m1(x, m2, vl);
        vuint32m1_t b = __riscv_vsrl_vx_u32m1(x, 2, vl);
        b = __riscv_vand_vv_u32m1(b, m2, vl);
        x = __riscv_vadd_vv_u32m1(a, b, vl);

        t = __riscv_vsrl_vx_u32m1(x, 4, vl);
        x = __riscv_vadd_vv_u32m1(x, t, vl);
        x = __riscv_vand_vv_u32m1(x, m4, vl);
        t = __riscv_vsrl_vx_u32m1(x, 8, vl);
        x = __riscv_vadd_vv_u32m1(x, t, vl);
        t = __riscv_vsrl_vx_u32m1(x, 16, vl);
        x = __riscv_vadd_vv_u32m1(x, t, vl);

        vuint32m1_t bits = __riscv_vand_vx_u32m1(x, 0x3Fu, vl);
        vuint64m2_t bits64 = __riscv_vwaddu_vx_u64m2(bits, 0u, vl);
        vacc = __riscv_vadd_vv_u64m2(vacc, bits64, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t slot = __riscv_vadd_vx_u32m1(vid, (uint32_t)start_slot, vl);
        vuint32m1_t off = __riscv_vsll_vx_u32m1(slot, 2, vl);

        vuint32m1_t cur = __riscv_vloxei32_v_u32m1(st, off, vl);
        vuint32m1_t newv = cur;

        vbool32_t m_hi = __riscv_vmsgeu_vx_u32m1_b32(bits, threshold, vl);
        newv = __riscv_vadd_vv_u32m1_m(m_hi, newv, bits, vl);

        vbool32_t m_cur_nz = __riscv_vmsne_vx_u32m1_b32(cur, 0u, vl);
        vbool32_t m_lo = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(m_hi, vl), m_cur_nz, vl);
        newv = __riscv_vadd_vx_u32m1_m(m_lo, newv, (uint32_t)-1, vl);

        vbool32_t m_all = __riscv_vmsne_vx_u32m1_b32(vid, 0xFFFFFFFFu, vl);
        __riscv_vsoxei32_v_u32m1_m(m_all, st, off, newv, vl);

        step += (int)vl;
    }

    vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0ULL, 1);
    vuint64m1_t vred = __riscv_vredsum_vs_u64m2_u64m1(vacc, vzero, vlmax);
    uint64_t tmp;
    __riscv_vse64_v_u64m1(&tmp, vred, 1);
    return (unsigned long long)tmp;
}
