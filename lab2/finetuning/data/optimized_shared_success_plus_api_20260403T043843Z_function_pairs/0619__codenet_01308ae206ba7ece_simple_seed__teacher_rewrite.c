/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0619
 * Dataset record id: teacher::codenet_01308ae206ba7ece_simple_seed::grounded_direct_v1
 * sample_id: codenet_01308ae206ba7ece_simple_seed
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
int move_south_step_clear(int *restrict map, int width, int pos_x, int *restrict pos_y, int p, int cnt) {
    int steps = p > 0 ? p : 0;
    int start_y = *pos_y;

    for (int i = 0; i < steps; ++i) {
        int y = start_y - i - 1;
        int idx = pos_x * width + y;
        int v = map[idx];
        int hit = (v == 1);
        map[idx] = hit ? 0 : v;
        cnt -= hit;
    }

    *pos_y = start_y - steps;
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int move_south_step_clear(int *restrict map, int width, int pos_x, int *restrict pos_y, int p, int cnt)
{
    int steps = p > 0 ? p : 0;
    int start_y = *pos_y;

    if (steps <= 0) {
        *pos_y = start_y;
        return cnt;
    }

    int row_offset = pos_x * width;
    int base_y = start_y - steps;
    int32_t *ptr = (int32_t *)(map + row_offset + base_y);

    for (int i = 0; i < steps; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(steps - i));
        int32_t *pcur = ptr + i;

        vint32m1_t v = __riscv_vle32_v_i32m1(pcur, vl);
        vbool32_t m_hit = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(v, 0, m_hit, vl);
        __riscv_vse32_v_i32m1(pcur, vout, vl);
        cnt -= (int)__riscv_vcpop_m_b32(m_hit, vl);

        i += (int)vl;
    }

    *pos_y = start_y - steps;
    return cnt;
}
