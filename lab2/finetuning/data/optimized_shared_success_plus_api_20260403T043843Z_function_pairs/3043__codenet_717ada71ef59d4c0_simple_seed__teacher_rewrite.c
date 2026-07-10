/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3043
 * Dataset record id: teacher::codenet_717ada71ef59d4c0_simple_seed::grounded_direct_v1
 * sample_id: codenet_717ada71ef59d4c0_simple_seed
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
void simple_seed(int h, int y, int (*restrict g)[5]) {
    int x = 0;
    while (x < 5) {
        int d = 1;
        while (y + d < h && g[y + d][x] == 0) {
            g[y + d][x] = g[y + d - 1][x];
            g[y + d - 1][x] = 0;
            ++d;
        }
        ++x;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int h, int y, int (*restrict g)[5])
{
    int x = 0;
    while (x < 5) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(5 - x));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vbool32_t active = __riscv_vmseq_vx_i32m1_b32(vzero, 0, vl);

        for (int d = 1; y + d < h; ++d) {
            vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)&g[y + d][x], vl);
            vbool32_t is_zero = __riscv_vmseq_vx_i32m1_b32(vcur, 0, vl);
            active = __riscv_vmand_mm_b32(active, is_zero, vl);

            if (__riscv_vcpop_m_b32(active, vl) == 0) {
                break;
            }

            vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)&g[y + d - 1][x], vl);
            __riscv_vse32_v_i32m1_m(active, (int32_t *)&g[y + d][x], vprev, vl);
            __riscv_vse32_v_i32m1_m(active, (int32_t *)&g[y + d - 1][x], vzero, vl);
        }

        x += (int)vl;
    }
}
