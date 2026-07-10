/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5527
 * Dataset record id: teacher::codenet_dbab9ef155ee407d_simple_seed::grounded_direct_v1
 * sample_id: codenet_dbab9ef155ee407d_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int find_cheese_step_simple(const char *maze, const int *step, int h, int w, int cheese) {
    int n = h * w;
    for (int i = 0; i < n; ++i) {
        if (maze[i] == 'X' || step[i] == -1) {
            continue;
        }
        if (maze[i] - '0' == cheese) {
            return step[i];
        }
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_cheese_step_simple(const char *maze, const int *step, int h, int w, int cheese)
{
    int n = h * w;
    if (n <= 0) {
        return 0;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint8mf4_t vmaze = __riscv_vle8_v_u8mf4((const uint8_t *)(maze + i), vl);
        vint32m1_t vstep = __riscv_vle32_v_i32m1((const int32_t *)(step + i), vl);

        vbool32_t m_not_x = __riscv_vmsne_vx_u8mf4_b32(vmaze, (uint8_t)'X', vl);
        vbool32_t m_step_ok = __riscv_vmsne_vx_i32m1_b32(vstep, (int32_t)-1, vl);
        vuint8mf4_t vdig = __riscv_vsub_vx_u8mf4(vmaze, (uint8_t)'0', vl);
        vbool32_t m_cheese = __riscv_vmseq_vx_u8mf4_b32(vdig, (uint8_t)cheese, vl);

        vbool32_t m = __riscv_vmand_mm_b32(m_not_x, m_step_ok, vl);
        m = __riscv_vmand_mm_b32(m, m_cheese, vl);

        long idx = __riscv_vfirst_m_b32(m, vl);
        if (idx >= 0) {
            vint32m1_t vs = __riscv_vslidedown_vx_i32m1(vstep, (size_t)idx, vl);
            return (int)__riscv_vmv_x_s_i32m1_i32(vs);
        }

        i += (int)vl;
    }

    return 0;
}
