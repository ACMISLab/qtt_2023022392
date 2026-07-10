/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0764
 * Dataset record id: teacher::codenet_0f138926c7ce55fe_simple_seed::grounded_direct_v1
 * sample_id: codenet_0f138926c7ce55fe_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int grid_path_distance(const char *mp, int w, int si, int sj, int gi, int gj) {
    int i = si;
    int j = sj;
    int step_i = (gi >= si) ? 1 : -1;
    int step_j = (gj >= sj) ? 1 : -1;
    int dist = 0;
    for (; i != gi || j != gj; ++dist) {
        if (i != gi) {
            i += step_i;
        } else {
            j += step_j;
        }
        if (mp[i * w + j] == 'X') {
            return -1;
        }
    }
    return dist;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int grid_path_distance(const char *mp, int w, int si, int sj, int gi, int gj)
{
    int step_i = (gi >= si) ? 1 : -1;
    int step_j = (gj >= sj) ? 1 : -1;

    int dist_i = gi - si;
    if (dist_i < 0) dist_i = -dist_i;
    int dist_j = gj - sj;
    if (dist_j < 0) dist_j = -dist_j;

    size_t vlmax = __riscv_vsetvl_e8m1((size_t)-1);
    vbool8_t any_x = __riscv_vmclr_m_b8(vlmax);
    vuint8m1_t vid = __riscv_vid_v_u8m1(vlmax);

    if (dist_i != 0) {
        const uint8_t *p = (const uint8_t *)mp + (ptrdiff_t)(((si + step_i) * w) + sj);
        ptrdiff_t stride = (ptrdiff_t)step_i * (ptrdiff_t)w;
        size_t remaining = (size_t)dist_i;
        while (remaining) {
            if (remaining >= vlmax) {
                vuint8m1_t v = __riscv_vlse8_v_u8m1(p, stride, vlmax);
                vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'X', vlmax);
                any_x = __riscv_vmor_mm_b8(any_x, m, vlmax);
                p = p + stride * (ptrdiff_t)vlmax;
                remaining -= vlmax;
            } else {
                vbool8_t tmask =
                    __riscv_vmsltu_vx_u8m1_b8(vid, (uint8_t)remaining, vlmax);
                vuint8m1_t v = __riscv_vlse8_v_u8m1_m(tmask, p, stride, vlmax);
                vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'X', vlmax);
                m = __riscv_vmand_mm_b8(m, tmask, vlmax);
                any_x = __riscv_vmor_mm_b8(any_x, m, vlmax);
                break;
            }
        }
    }

    if (dist_j != 0) {
        const uint8_t *p = (const uint8_t *)mp + (ptrdiff_t)((gi * w) + (sj + step_j));
        ptrdiff_t stride = (ptrdiff_t)step_j;
        size_t remaining = (size_t)dist_j;
        while (remaining) {
            if (remaining >= vlmax) {
                vuint8m1_t v = __riscv_vlse8_v_u8m1(p, stride, vlmax);
                vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'X', vlmax);
                any_x = __riscv_vmor_mm_b8(any_x, m, vlmax);
                p = p + stride * (ptrdiff_t)vlmax;
                remaining -= vlmax;
            } else {
                vbool8_t tmask =
                    __riscv_vmsltu_vx_u8m1_b8(vid, (uint8_t)remaining, vlmax);
                vuint8m1_t v = __riscv_vlse8_v_u8m1_m(tmask, p, stride, vlmax);
                vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'X', vlmax);
                m = __riscv_vmand_mm_b8(m, tmask, vlmax);
                any_x = __riscv_vmor_mm_b8(any_x, m, vlmax);
                break;
            }
        }
    }

    if (__riscv_vcpop_m_b8(any_x, vlmax) != 0)
        return -1;
    return dist_i + dist_j;
}
