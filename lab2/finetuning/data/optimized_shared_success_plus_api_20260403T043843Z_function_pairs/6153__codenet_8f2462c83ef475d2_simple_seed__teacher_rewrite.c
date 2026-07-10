/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6153
 * Dataset record id: teacher::codenet_8f2462c83ef475d2_simple_seed::whitelist_strict_v1
 * sample_id: codenet_8f2462c83ef475d2_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int find_min_pair_from_candidates(const int *pairs, int n, int length2, int h, int *minHeight, int *minWidth) {
    int minLength = 255000;
    int bestHeight = 151;
    int bestWidth = 0;
    for (int i = 0; i < n; ++i) {
        int height = pairs[2 * i];
        int width = pairs[2 * i + 1];
        int l = height * height + width * width;
        if (length2 < l || (length2 == l && h < height)) {
            if (minLength > l || (minLength == l && bestHeight > height)) {
                minLength = l;
                bestHeight = height;
                bestWidth = width;
            }
        }
    }
    *minHeight = bestHeight;
    *minWidth = bestWidth;
    return minLength;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_min_pair_from_candidates(const int *pairs, int n, int length2, int h, int *minHeight, int *minWidth)
{
    int minLength = 255000;
    int bestHeight = 151;
    int bestWidth = 0;

    const long long key_inf = 0x7fffffffffffffffLL;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint64m2_t vbest = __riscv_vmv_v_x_i64m2(key_inf, vlmax);

    const int32_t *pairs32 = (const int32_t *)pairs;
    const ptrdiff_t byte_stride = (ptrdiff_t)sizeof(int32_t) * (ptrdiff_t)2;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *base = pairs32 + (ptrdiff_t)(2 * i);
        const vint32m1_t vh = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        const vint32m1_t vw = __riscv_vlse32_v_i32m1(base + 1, byte_stride, vl);

        const vint32m1_t vh2 = __riscv_vmul_vv_i32m1(vh, vh, vl);
        const vint32m1_t vw2 = __riscv_vmul_vv_i32m1(vw, vw, vl);
        const vint32m1_t vlvec = __riscv_vadd_vv_i32m1(vh2, vw2, vl);

        vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vlvec, length2, vl);
        const vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vlvec, length2, vl);
        const vbool32_t mhgt = __riscv_vmsgt_vx_i32m1_b32(vh, h, vl);
        m = __riscv_vmor_mm_b32(m, __riscv_vmand_mm_b32(meq, mhgt, vl), vl);

        const vbool32_t mlt_sentinel = __riscv_vmslt_vx_i32m1_b32(vlvec, 255000, vl);
        const vbool32_t meq_sentinel = __riscv_vmseq_vx_i32m1_b32(vlvec, 255000, vl);
        const vbool32_t mhlt151 = __riscv_vmslt_vx_i32m1_b32(vh, 151, vl);
        const vbool32_t m_allowed =
            __riscv_vmor_mm_b32(mlt_sentinel, __riscv_vmand_mm_b32(meq_sentinel, mhlt151, vl), vl);
        m = __riscv_vmand_mm_b32(m, m_allowed, vl);

        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vidx = __riscv_vadd_vx_u32m1(vidx, (uint32_t)i, vl);
        vidx = __riscv_vand_vx_u32m1(vidx, 0xFFFFFFu, vl);

        vuint32m1_t vh_u = __riscv_vreinterpret_v_i32m1_u32m1(vh);
        vh_u = __riscv_vand_vx_u32m1(vh_u, 0xFFu, vl);
        const vuint32m1_t vlow32 =
            __riscv_vadd_vv_u32m1(__riscv_vsll_vx_u32m1(vh_u, 24, vl), vidx, vl);

        const vuint64m2_t l64 = __riscv_vzext_vf2_u64m2(__riscv_vreinterpret_v_i32m1_u32m1(vlvec), vl);
        vuint64m2_t vkey_hi = __riscv_vsll_vx_u64m2(l64, 32, vl);
        const vuint64m2_t vlow64 = __riscv_vzext_vf2_u64m2(vlow32, vl);
        const vuint64m2_t vkey_u = __riscv_vadd_vv_u64m2(vkey_hi, vlow64, vl);
        vint64m2_t vkey = __riscv_vreinterpret_v_u64m2_i64m2(vkey_u);

        const vint64m2_t vinf = __riscv_vmv_v_x_i64m2(key_inf, vl);
        vkey = __riscv_vmerge_vvm_i64m2(vinf, vkey, m, vl);
        vbest = __riscv_vmin_vv_i64m2(vbest, vkey, vl);

        i += (int)vl;
    }

    const vint64m1_t vinit = __riscv_vmv_v_x_i64m1(key_inf, vlmax);
    const vint64m1_t vred = __riscv_vredmin_vs_i64m2_i64m1(vbest, vinit, vlmax);
    const long long best_key = __riscv_vmv_x_s_i64m1_i64(vred);

    if (best_key != key_inf) {
        minLength = (int)((unsigned long long)best_key >> 32);
        const unsigned int low = (unsigned int)best_key;
        bestHeight = (int)(low >> 24);
        const unsigned int idx = low & 0xFFFFFFu;
        bestWidth = pairs[2 * (int)idx + 1];
    }

    *minHeight = bestHeight;
    *minWidth = bestWidth;
    return minLength;
}
