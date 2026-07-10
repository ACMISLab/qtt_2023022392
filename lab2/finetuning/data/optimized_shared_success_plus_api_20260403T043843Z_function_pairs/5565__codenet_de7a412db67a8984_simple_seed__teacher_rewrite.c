/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5565
 * Dataset record id: teacher::codenet_de7a412db67a8984_simple_seed::grounded_direct_v1
 * sample_id: codenet_de7a412db67a8984_simple_seed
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
int init_far_from_map(const char *map, int *far, int total, int inf) {
    int i = 0;
    int count = 0;
    while (i < total) {
        if (map[i] != 'X') {
            far[i] = 0;
            ++count;
        } else {
            far[i] = inf;
        }
        ++i;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_far_from_map(const char *map, int *far, int total, int inf)
{
    if (total <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));

        vuint8mf4_t vmap = __riscv_vle8_v_u8mf4((const uint8_t *)(map + i), vl);
        vbool32_t m_isX = __riscv_vmseq_vx_u8mf4_b32(vmap, (uint8_t)'X', vl);
        vbool32_t m_nonX = __riscv_vmsne_vx_u8mf4_b32(vmap, (uint8_t)'X', vl);

        vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
        vout = __riscv_vmerge_vxm_i32m1(vout, inf, m_isX, vl);
        __riscv_vse32_v_i32m1((int32_t *)(far + i), vout, vl);

        vint32m1_t vinc = __riscv_vmv_v_x_i32m1(0, vl);
        vinc = __riscv_vmerge_vxm_i32m1(vinc, 1, m_nonX, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    int32_t cnt_buf[vlmax];
    __riscv_vse32_v_i32m1(cnt_buf, vacc, vlmax);

    int count = 0;
    for (size_t k = 0; k < vlmax; ++k) {
        count += (int)cnt_buf[k];
    }
    return count;
}
