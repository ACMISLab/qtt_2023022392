/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6887
 * Dataset record id: teacher::codenet_768caed0b977474c_simple_seed::grounded_direct_v1
 * sample_id: codenet_768caed0b977474c_simple_seed
 * split: val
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
void check(char c, int p, int cols, int *map, int *pos, int *cnt) {
    int step = (c == 'N') ? 1 : ((c == 'E') ? cols : 0);
    for (int i = 0; i < p; ++i) {
        *pos += step;
        int value = map[*pos];
        int hit = (value == 1);
        map[*pos] = hit ? 0 : value;
        *cnt -= hit;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void check(char c, int p, int cols, int *map, int *pos, int *cnt)
{
    int step = (c == 'N') ? 1 : ((c == 'E') ? cols : 0);
    if (p <= 0) {
        return;
    }

    if (step == 0) {
        int idx = *pos;
        int value = map[idx];
        if (value == 1) {
            map[idx] = 0;
            *cnt -= 1;
        }
        return;
    }

    if (step == 1) {
        int idx = *pos + 1;
        int remaining = p;

        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vint32m1_t vhit_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (remaining > 0) {
            int chunk = remaining;
            if ((size_t)chunk > vlmax) {
                chunk = (int)vlmax;
            }

            vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)chunk, vlmax);
            vint32m1_t v = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(map + idx), vlmax);
            vbool32_t m_inactive = __riscv_vmnot_m_b32(m_active, vlmax);
            v = __riscv_vmerge_vxm_i32m1(v, 0, m_inactive, vlmax);

            vbool32_t m_hit = __riscv_vmseq_vx_i32m1_b32(v, 1, vlmax);
            vint32m1_t v_new = __riscv_vmerge_vxm_i32m1(v, 0, m_hit, vlmax);

            __riscv_vse32_v_i32m1_m(m_active, (int32_t *)(map + idx), v_new, vlmax);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vhit = __riscv_vmerge_vxm_i32m1(vzero, 1, m_hit, vlmax);
            vhit_acc = __riscv_vadd_vv_i32m1(vhit_acc, vhit, vlmax);

            idx += chunk;
            remaining -= chunk;
        }

        *pos += p;

        size_t vl1 = __riscv_vsetvl_e32m1(1);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl1);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vhit_acc, vacc, vlmax);

        int32_t hit_total = 0;
        __riscv_vse32_v_i32m1(&hit_total, red, vl1);

        *cnt -= (int)hit_total;
        return;
    }

    for (int i = 0; i < p; ++i) {
        *pos += step;
        int value = map[*pos];
        int hit = (value == 1);
        map[*pos] = hit ? 0 : value;
        *cnt -= hit;
    }
}
