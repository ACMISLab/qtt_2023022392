/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2612
 * Dataset record id: teacher::codenet_5f04be02bfd39faf_variant_a::grounded_direct_v1
 * sample_id: codenet_5f04be02bfd39faf_variant_a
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
int build_strided_prime_score(int n, unsigned char *mask, const int *values, int stride, int min_value) {
    if (n <= 0 || mask == 0 || stride <= 0) return 0;

    for (int i = 0; i < n; ++i) {
        mask[i] = 1;
    }
    mask[0] = 0;
    if (n > 1) {
        mask[1] = 0;
    }

    int limit = 1;
    while ((long long)(limit + 1) * (limit + 1) < n) {
        ++limit;
    }

    for (int p = 2; p <= limit; ++p) {
        if (mask[p] == 0) continue;
        for (int idx = p * p; idx < n; idx += p) {
            mask[idx] = 0;
        }
    }

    int score = 0;
    for (int i = 2; i < n; i += stride) {
        if (mask[i] != 0) {
            int v = values ? values[i] : i;
            if (v >= min_value) {
                score += v;
            } else {
                score += 1;
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_prime_score(int n, unsigned char *mask, const int *values, int stride, int min_value)
{
    if (n <= 0 || mask == 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        vuint8m8_t vone = __riscv_vmv_v_x_u8m8(1, vl);
        __riscv_vse8_v_u8m8(mask + i, vone, vl);
        i += (int)vl;
    }

    mask[0] = 0;
    if (n > 1) {
        mask[1] = 0;
    }

    int limit = 1;
    while ((long long)(limit + 1) * (long long)(limit + 1) < (long long)n) {
        ++limit;
    }

    for (int p = 2; p <= limit; ++p) {
        if (mask[p] == 0) {
            continue;
        }
        for (int idx = p * p; idx < n; idx += p) {
            mask[idx] = 0;
        }
    }

    int count = 0;
    if (n > 2) {
        count = (n - 3) / stride + 1;
    }

    if (count <= 0) {
        return 0;
    }

    const size_t vlmax4 = __riscv_vsetvl_e32m4((size_t)-1);
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax4);
    long vstride32 = (long)stride * (long)sizeof(int);
    long vstride8 = (long)stride;

    if (values) {
        for (int t = 0; t < count; ) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(count - t));

            const int *vbase = values + 2 + (ptrdiff_t)t * (ptrdiff_t)stride;
            const unsigned char *mbase = mask + 2 + (ptrdiff_t)t * (ptrdiff_t)stride;
            vuint8m1_t vm8 = __riscv_vlse8_v_u8m1(mbase, vstride8, vl);
            vbool8_t m_keep = __riscv_vmsne_vx_u8m1_b8(vm8, 0, vl);

            vint32m4_t vv = __riscv_vlse32_v_i32m4(vbase, vstride32, vl);
            vbool8_t m_lt = __riscv_vmslt_vx_i32m4_b8(vv, min_value, vl);
            vint32m4_t vsel = __riscv_vmerge_vxm_i32m4(vv, 1, m_lt, vl);
            vint32m4_t vcontrib =
                __riscv_vmerge_vxm_i32m4(vsel, 0, __riscv_vmnot_m_b8(m_keep, vl), vl);
            vacc = __riscv_vadd_vv_i32m4(vacc, vcontrib, vl);

            t += (int)vl;
        }
    } else {
        for (int t = 0; t < count; ) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(count - t));

            const unsigned char *mbase = mask + 2 + (ptrdiff_t)t * (ptrdiff_t)stride;
            vuint8m1_t vm8 = __riscv_vlse8_v_u8m1(mbase, vstride8, vl);
            vbool8_t m_keep = __riscv_vmsne_vx_u8m1_b8(vm8, 0, vl);

            vint32m4_t vid =
                __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vid_v_u32m4(vl));
            vid = __riscv_vadd_vx_i32m4(vid, t, vl);
            vint32m4_t vidx = __riscv_vmul_vx_i32m4(vid, stride, vl);
            vidx = __riscv_vadd_vx_i32m4(vidx, 2, vl);

            vbool8_t m_lt = __riscv_vmslt_vx_i32m4_b8(vidx, min_value, vl);
            vint32m4_t vsel = __riscv_vmerge_vxm_i32m4(vidx, 1, m_lt, vl);
            vint32m4_t vcontrib =
                __riscv_vmerge_vxm_i32m4(vsel, 0, __riscv_vmnot_m_b8(m_keep, vl), vl);
            vacc = __riscv_vadd_vv_i32m4(vacc, vcontrib, vl);

            t += (int)vl;
        }
    }

    vint32m1_t vreduce0 = __riscv_vmv_v_x_i32m1(0, vlmax4);
    vint32m1_t vtot = __riscv_vredsum_vs_i32m4_i32m1(vacc, vreduce0, vlmax4);
    return __riscv_vmv_x_s_i32m1_i32(vtot);
}
