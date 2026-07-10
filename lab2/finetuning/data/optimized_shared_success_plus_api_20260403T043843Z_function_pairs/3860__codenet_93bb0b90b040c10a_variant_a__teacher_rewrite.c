/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3860
 * Dataset record id: teacher::codenet_93bb0b90b040c10a_variant_a::grounded_direct_v1
 * sample_id: codenet_93bb0b90b040c10a_variant_a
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
long long fold_stride_pairs_subtractive(const int *data, int count, int stride) {
    long long total = 0;
    int i = 0;

    if (data == 0 || count <= 0 || stride <= 0) {
        return 0;
    }

    while (i < count) {
        long long a = (long long)*(data + i * stride);
        long long b;

        if (a < 0) {
            a = -a;
        }

        if (i + 1 < count) {
            b = (long long)*(data + (i + 1) * stride);
            if (b < 0) {
                b = -b;
            }
        } else {
            b = total;
            if (b < 0) {
                b = -b;
            }
        }

        if (a == 0) {
            total += b;
            i += 2;
            continue;
        }
        if (b == 0) {
            total += a;
            i += 2;
            continue;
        }

        do {
            if (a < b) {
                long long t = a;
                a = b;
                b = t;
            }
            a -= b;
            if (a == 0) {
                a = b;
                break;
            }
        } while (1);

        if ((a & 1LL) == 0) {
            total += a;
        } else {
            total += a + (i / 2);
        }

        i += 2;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long fold_stride_pairs_subtractive(const int *data, int count, int stride)
{
    if (data == 0 || count <= 0 || stride <= 0) {
        return 0;
    }

    const int pair_count = count / 2;
    const ptrdiff_t byte_stride_pair =
        (ptrdiff_t)(2 * (ptrdiff_t)stride) * (ptrdiff_t)sizeof(int32_t);

    const size_t vlmax64 = __riscv_vsetvlmax_e64m2();
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax64);

    int p = 0;
    while (p < pair_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_count - p));

        int i0 = p * 2;
        const int32_t *base_a =
            (const int32_t *)(data + (ptrdiff_t)i0 * (ptrdiff_t)stride);
        const int32_t *base_b =
            (const int32_t *)(data + (ptrdiff_t)(i0 + 1) * (ptrdiff_t)stride);

        const vint32m1_t va_s = __riscv_vlse32_v_i32m1(base_a, byte_stride_pair, vl);
        const vint32m1_t vb_s = __riscv_vlse32_v_i32m1(base_b, byte_stride_pair, vl);

        const vint32m1_t sa = __riscv_vsra_vx_i32m1(va_s, 31, vl);
        const vint32m1_t sb = __riscv_vsra_vx_i32m1(vb_s, 31, vl);
        const vint32m1_t abs_a_s =
            __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(va_s, sa, vl), sa, vl);
        const vint32m1_t abs_b_s =
            __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vb_s, sb, vl), sb, vl);

        vuint32m1_t a = __riscv_vreinterpret_v_i32m1_u32m1(abs_a_s);
        vuint32m1_t b = __riscv_vreinterpret_v_i32m1_u32m1(abs_b_s);

        const vbool32_t a_zero = __riscv_vmseq_vx_u32m1_b32(a, 0u, vl);
        const vbool32_t b_zero = __riscv_vmseq_vx_u32m1_b32(b, 0u, vl);
        const vbool32_t any_zero = __riscv_vmor_mm_b32(a_zero, b_zero, vl);
        const vbool32_t both_nz = __riscv_vmnot_m_b32(any_zero, vl);

        vbool32_t active = both_nz;
        while (__riscv_vcpop_m_b32(active, vl) != 0) {
            const vuint32m1_t a_flip = __riscv_vxor_vx_u32m1(a, 0x80000000u, vl);
            const vuint32m1_t b_flip = __riscv_vxor_vx_u32m1(b, 0x80000000u, vl);
            const vbool32_t m_lt =
                __riscv_vmslt_vv_i32m1_b32(__riscv_vreinterpret_v_u32m1_i32m1(a_flip),
                                           __riscv_vreinterpret_v_u32m1_i32m1(b_flip),
                                           vl);
            const vbool32_t m_swap = __riscv_vmand_mm_b32(active, m_lt, vl);

            const vuint32m1_t a_tmp = a;
            a = __riscv_vmerge_vvm_u32m1(a, b, m_swap, vl);
            b = __riscv_vmerge_vvm_u32m1(b, a_tmp, m_swap, vl);

            const vuint32m1_t a_sub = __riscv_vsub_vv_u32m1(a, b, vl);
            a = __riscv_vmerge_vvm_u32m1(a, a_sub, active, vl);

            const vbool32_t a_now_zero = __riscv_vmseq_vx_u32m1_b32(a, 0u, vl);
            const vbool32_t done = __riscv_vmand_mm_b32(active, a_now_zero, vl);
            a = __riscv_vmerge_vvm_u32m1(a, b, done, vl);
            active = __riscv_vmand_mm_b32(active, __riscv_vmnot_m_b32(done, vl), vl);
        }

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t vpair = __riscv_vadd_vx_u32m1(vid, (uint32_t)p, vl);

        const vuint32m1_t and1 = __riscv_vand_vx_u32m1(a, 1u, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(and1, 0u, vl);
        m_odd = __riscv_vmand_mm_b32(both_nz, m_odd, vl);

        const vuint32m1_t a_plus = __riscv_vadd_vv_u32m1(a, vpair, vl);
        const vuint32m1_t gcd_contrib = __riscv_vmerge_vvm_u32m1(a, a_plus, m_odd, vl);

        vuint32m1_t contrib = a;
        contrib = __riscv_vmerge_vvm_u32m1(contrib, b, a_zero, vl);
        contrib = __riscv_vmerge_vvm_u32m1(contrib, gcd_contrib, both_nz, vl);

        const vuint64m2_t contrib64 = __riscv_vzext_vf2_u64m2(contrib, vl);
        const vint64m2_t contrib_s = __riscv_vreinterpret_v_u64m2_i64m2(contrib64);
        vacc = __riscv_vadd_vv_i64m2(vacc, contrib_s, vl);

        p += (int)vl;
    }

    const size_t vlred = __riscv_vsetvl_e64m2(vlmax64);
    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlred);
    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlred);
    long long total = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    if ((count & 1) != 0) {
        int i = count - 1;
        long long a = (long long)data[(ptrdiff_t)i * (ptrdiff_t)stride];
        long long b = (long long)total;

        if (a < 0) {
            a = -a;
        }
        if (b < 0) {
            b = -b;
        }

        if (a == 0) {
            total += b;
        } else if (b == 0) {
            total += a;
        } else {
            for (;;) {
                if (a < b) {
                    long long t = a;
                    a = b;
                    b = t;
                }
                a -= b;
                if (a == 0) {
                    a = b;
                    break;
                }
            }

            if ((a & 1LL) == 0) {
                total += a;
            } else {
                total += a + (long long)(i / 2);
            }
        }
    }

    return total;
}
