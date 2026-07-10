/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2282
 * Dataset record id: teacher::codenet_5279ecfefea1872c_simple_seed::grounded_direct_v1
 * sample_id: codenet_5279ecfefea1872c_simple_seed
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
int changeNum(const char *restrict str, int n) {
    int num = 0;
    int K = 1;
    for (int i = n - 1; i >= 0; --i) {
        num += (str[i] - '0') * K;
        K *= 10;
    }
    return num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int changeNum(const char *restrict str, int n)
{
    if (n <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m4();
    const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);

    uint32_t pow10_lane[vlmax];
    uint32_t p10 = 1u;
    for (size_t i = 0; i < vlmax; ++i) {
        pow10_lane[i] = p10;
        p10 *= 10u;
    }
    const vuint32m4_t vpow10 = __riscv_vle32_v_u32m4(pow10_lane, vlmax);

    vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0u, vlmax);
    uint32_t base = 1u;

    const uint8_t *s = (const uint8_t *)str;
    const ptrdiff_t stride = (ptrdiff_t)-1;
    size_t pos = (size_t)n;

    while (pos) {
        const size_t chunk = (pos >= vlmax) ? vlmax : pos;
        const vbool8_t m_act = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)chunk, vlmax);

        const uint8_t *p = s + (ptrdiff_t)(pos - 1);
        const vuint8m1_t vch = __riscv_vlse8_v_u8m1_m(m_act, p, stride, vlmax);
        const vuint8m1_t vdig8 = __riscv_vsub_vx_u8m1(vch, (uint8_t)'0', vlmax);
        const vuint32m4_t vdig = __riscv_vzext_vf4_u32m4(vdig8, vlmax);

        const vuint32m4_t vweight = __riscv_vmul_vx_u32m4(vpow10, base, vlmax);
        const vuint32m4_t vprod = __riscv_vmul_vv_u32m4(vdig, vweight, vlmax);
        vacc = __riscv_vadd_vv_u32m4_m(m_act, vacc, vprod, vlmax);

        for (size_t k = 0; k < chunk; ++k) {
            base *= 10u;
        }
        pos -= chunk;
    }

    const vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, 1);
    const vuint32m1_t vsum = __riscv_vredsum_vs_u32m4_u32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vsum);
}
