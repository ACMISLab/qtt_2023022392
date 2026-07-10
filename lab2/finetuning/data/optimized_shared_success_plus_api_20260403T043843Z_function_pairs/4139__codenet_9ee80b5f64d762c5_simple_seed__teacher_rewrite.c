/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4139
 * Dataset record id: teacher::codenet_9ee80b5f64d762c5_simple_seed::grounded_direct_v1
 * sample_id: codenet_9ee80b5f64d762c5_simple_seed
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
_Bool strCmp(const char *restrict base, const char *restrict comp) {
    int length1 = 0, length2 = 0;
    for (int i = 0; base[i] != '\0'; ++i) {
        ++length1;
    }
    for (int i = 0; comp[i] != '\0'; ++i) {
        ++length2;
    }
    if (length1 != length2) {
        return 0;
    }

    _Bool same = 1;
    for (int i = 0; i < length1; ++i) {
        same = (_Bool)(same & (base[i] == comp[i]));
    }
    return same;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool strCmp(const char *restrict base, const char *restrict comp)
{
    int length1 = 0, length2 = 0;
    for (int i = 0; base[i] != '\0'; ++i) {
        ++length1;
    }
    for (int i = 0; comp[i] != '\0'; ++i) {
        ++length2;
    }
    if (length1 != length2) {
        return 0;
    }

    const size_t n = (size_t)length1;
    if (n == 0) {
        return 1;
    }

    const uint8_t *a = (const uint8_t *)(const void *)base;
    const uint8_t *b = (const uint8_t *)(const void *)comp;

    const size_t vlmax = __riscv_vsetvl_e8m1(n);
    const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
    vuint8m1_t vacc = __riscv_vmv_v_x_u8m1(0, vlmax);

    for (size_t i = 0; i < n; i += vlmax) {
        size_t rem = n - i;
        if (rem > (size_t)0xffffffffu) {
            rem = (size_t)0xffffffffu;
        }

        vbool8_t m_act = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)rem, vlmax);

        vuint8m1_t va = __riscv_vle8_v_u8m1_m(m_act, a + i, vlmax);
        va = __riscv_vmerge_vxm_u8m1(va, 0, __riscv_vmnot_m_b8(m_act, vlmax), vlmax);

        vuint8m1_t vb = __riscv_vle8_v_u8m1_m(m_act, b + i, vlmax);
        vb = __riscv_vmerge_vxm_u8m1(vb, 0, __riscv_vmnot_m_b8(m_act, vlmax), vlmax);

        vuint8m1_t vx = __riscv_vxor_vv_u8m1(va, vb, vlmax);
        vacc = __riscv_vor_vv_u8m1(vacc, vx, vlmax);
    }

    vbool8_t mm = __riscv_vmsne_vx_u8m1_b8(vacc, 0, vlmax);
    return __riscv_vcpop_m_b8(mm, vlmax) == 0;
}
