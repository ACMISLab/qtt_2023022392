/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6201
 * Dataset record id: teacher::codenet_a9ffc6ff12c49ec4_simple_seed::whitelist_strict_v1
 * sample_id: codenet_a9ffc6ff12c49ec4_simple_seed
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
int simple_cheese_step(const char *map, int *count, int size, int start_idx, int target_idx) {
    int i = 0;
    count[start_idx] = 0;
    while (i < size) {
        if (map[i] != 'X' && count[i] > count[start_idx] + 1) {
            count[i] = count[start_idx] + 1;
        }
        ++i;
    }
    return count[target_idx];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_cheese_step(const char *map, int *count, int size, int start_idx, int target_idx)
{
    count[start_idx] = 0;
    const int32_t base = 1;

    for (int i = 0; i < size; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(size - i));

        vint32m4_t vcnt = __riscv_vle32_v_i32m4((const int32_t *)(count + i), vl);
        vint8m1_t vmap = __riscv_vle8_v_i8m1((const int8_t *)(map + i), vl);

        vbool8_t m_map = __riscv_vmsne_vx_i8m1_b8(vmap, (int8_t)'X', vl);
        vbool8_t m_gt = __riscv_vmsgt_vx_i32m4_b8(vcnt, base, vl);
        vbool8_t m = __riscv_vmand_mm_b8(m_map, m_gt, vl);

        vint32m4_t vbase = __riscv_vmv_v_x_i32m4(base, vl);
        __riscv_vse32_v_i32m4_m(m, (int32_t *)(count + i), vbase, vl);

        i += (int)vl;
    }

    return count[target_idx];
}
