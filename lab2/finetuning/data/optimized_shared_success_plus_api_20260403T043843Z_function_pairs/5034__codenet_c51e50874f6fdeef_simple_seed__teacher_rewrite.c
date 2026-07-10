/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5034
 * Dataset record id: teacher::codenet_c51e50874f6fdeef_simple_seed::grounded_direct_v1
 * sample_id: codenet_c51e50874f6fdeef_simple_seed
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
_Bool row_segment_hit(const int *restrict row, int l, int r) {
    _Bool hit = 1;
    const int base = row[l];
    for (int i = l; i < r; ++i) {
        const int v = row[i];
        hit &= (base == v) && (v != 0);
    }
    return hit;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool row_segment_hit(const int *restrict row, int l, int r)
{
    const int base = row[l];
    if (l >= r)
        return 1;

    const int32_t base32 = (int32_t)base;
    const int32_t *p = (const int32_t *)(row + l);
    const size_t len = (size_t)(r - l);

    const size_t vlmax = __riscv_vsetvl_e32m1(len);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(1, vlmax);

    size_t i = 0;
    for (; i + vlmax <= len; i += vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vlmax);
        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, base32, vlmax);
        vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(v, 0, vlmax);
        vbool32_t mok = __riscv_vmand_mm_b32(meq, mnz, vlmax);
        vint32m1_t vcond = __riscv_vmerge_vxm_i32m1(vzero, 1, mok, vlmax);
        vacc = __riscv_vand_vv_i32m1(vacc, vcond, vlmax);
    }

    const size_t rem = len - i;
    if (rem) {
        vbool32_t mrem = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
        vint32m1_t v = __riscv_vle32_v_i32m1_m(mrem, p + i, vlmax);
        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, base32, vlmax);
        vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(v, 0, vlmax);
        vbool32_t mok = __riscv_vmand_mm_b32(meq, mnz, vlmax);

        vbool32_t mok_active = __riscv_vmand_mm_b32(mok, mrem, vlmax);
        vbool32_t minactive = __riscv_vmnot_m_b32(mrem, vlmax);
        vbool32_t mall = __riscv_vmor_mm_b32(minactive, mok_active, vlmax);

        vint32m1_t vcond = __riscv_vmerge_vxm_i32m1(vzero, 1, mall, vlmax);
        vacc = __riscv_vand_vv_i32m1(vacc, vcond, vlmax);
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(1, vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vacc, vinit, vlmax);
    return (__riscv_vmv_x_s_i32m1_i32(vred) != 0);
}
