/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4656
 * Dataset record id: teacher::codenet_b42385b18eb8a734_simple_seed::grounded_direct_v1
 * sample_id: codenet_b42385b18eb8a734_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int parse_mcxi(const char *x, int n, const char mcxi[4], const int v[4]) {
    int sum = 0;
    int d = 1;
    for (int i = 0; i < n; ++i) {
        if (x[i] >= '0' && x[i] <= '9') {
            d = x[i] - '0';
        } else {
            for (int j = 0; j < 4; ++j) {
                if (x[i] != mcxi[j]) continue;
                sum += d * v[j];
                d = 1;
                break;
            }
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_mcxi(const char *x, int n, const char mcxi[4], const int v[4])
{
    if (n <= 0) {
        return 0;
    }

    const unsigned char *s = (const unsigned char *)x;
    const size_t len = (size_t)n;

    const unsigned char c0 = (unsigned char)mcxi[0];
    const unsigned char c1 = (unsigned char)mcxi[1];
    const unsigned char c2 = (unsigned char)mcxi[2];
    const unsigned char c3 = (unsigned char)mcxi[3];
    const int v0 = v[0];
    const int v1 = v[1];
    const int v2 = v[2];
    const int v3 = v[3];

    const size_t vlmax = __riscv_vsetvl_e8m1(len);
    const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    unsigned char prev = (unsigned char)'1';

    for (size_t idx = 0; idx < len; idx += vlmax) {
        size_t rem = len - idx;
        if (rem > (size_t)0xffffffffu) {
            rem = (size_t)0xffffffffu;
        }

        const vbool8_t m_act = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)rem, vlmax);
        vuint8m1_t vc = __riscv_vle8_v_u8m1_m(m_act, s + idx, vlmax);
        vc = __riscv_vmerge_vxm_u8m1(vc, 0, __riscv_vmnot_m_b8(m_act, vlmax), vlmax);

        const vuint8m1_t vp = __riscv_vslide1up_vx_u8m1(vc, prev, vlmax);

        size_t chunk = len - idx;
        if (chunk > vlmax) {
            chunk = vlmax;
        }
        prev = s[idx + chunk - 1];

        const vbool8_t mdig_ge0 = __riscv_vmsgeu_vx_u8m1_b8(vp, (unsigned char)'0', vlmax);
        const vbool8_t mdig_le9 = __riscv_vmsleu_vx_u8m1_b8(vp, (unsigned char)'9', vlmax);
        const vbool8_t mdig = __riscv_vmand_mm_b8(mdig_ge0, mdig_le9, vlmax);
        const vuint8m1_t vp_m0 = __riscv_vsub_vx_u8m1(vp, (unsigned char)'0', vlmax);
        const vuint8m1_t vmult_u8 =
            __riscv_vmerge_vxm_u8m1(vp_m0, 1, __riscv_vmnot_m_b8(mdig, vlmax), vlmax);
        const vuint32m4_t vmult_u32 = __riscv_vzext_vf4_u32m4(vmult_u8, vlmax);
        const vint32m4_t vmult = __riscv_vreinterpret_v_u32m4_i32m4(vmult_u32);

        const vbool8_t c_dig_ge0 = __riscv_vmsgeu_vx_u8m1_b8(vc, (unsigned char)'0', vlmax);
        const vbool8_t c_dig_le9 = __riscv_vmsleu_vx_u8m1_b8(vc, (unsigned char)'9', vlmax);
        const vbool8_t c_is_digit = __riscv_vmand_mm_b8(c_dig_ge0, c_dig_le9, vlmax);

        const vbool8_t m0 = __riscv_vmseq_vx_u8m1_b8(vc, c0, vlmax);
        const vbool8_t m1 = __riscv_vmseq_vx_u8m1_b8(vc, c1, vlmax);
        const vbool8_t m2 = __riscv_vmseq_vx_u8m1_b8(vc, c2, vlmax);
        const vbool8_t m3 = __riscv_vmseq_vx_u8m1_b8(vc, c3, vlmax);

        vint32m4_t vbase = __riscv_vmv_v_x_i32m4(0, vlmax);
        vbase = __riscv_vmerge_vxm_i32m4(vbase, v3, m3, vlmax);
        vbase = __riscv_vmerge_vxm_i32m4(vbase, v2, m2, vlmax);
        vbase = __riscv_vmerge_vxm_i32m4(vbase, v1, m1, vlmax);
        vbase = __riscv_vmerge_vxm_i32m4(vbase, v0, m0, vlmax);
        vbase = __riscv_vmerge_vxm_i32m4(vbase, 0, c_is_digit, vlmax);
        vbase = __riscv_vmerge_vxm_i32m4(vbase, 0, __riscv_vmnot_m_b8(m_act, vlmax), vlmax);

        const vint32m4_t vcontrib = __riscv_vmul_vv_i32m4(vbase, vmult, vlmax);
        vacc = __riscv_vadd_vv_i32m4(vacc, vcontrib, vlmax);
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero, vlmax);

    int total = 0;
    __riscv_vse32_v_i32m1(&total, vred, 1);
    return total;
}
