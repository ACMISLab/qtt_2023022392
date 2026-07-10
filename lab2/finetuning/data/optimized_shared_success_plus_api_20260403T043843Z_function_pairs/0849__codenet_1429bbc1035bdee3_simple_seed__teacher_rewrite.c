/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0849
 * Dataset record id: teacher::codenet_1429bbc1035bdee3_simple_seed::grounded_direct_v1
 * sample_id: codenet_1429bbc1035bdee3_simple_seed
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
void apply_gravity_simple(int h, int (*restrict g)[5]) {
    for (int y = h - 2; y >= 0; --y) {
        for (int x = 0; x < 5; ++x) {
            int d = 1;
            while (y + d < h && g[y + d][x] == 0) {
                g[y + d][x] = g[y + d - 1][x];
                g[y + d - 1][x] = 0;
                ++d;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_gravity_simple(int h, int (*restrict g)[5])
{
    size_t vl = __riscv_vsetvl_e32m4(5);
    if (vl < 5) {
        for (int y = h - 2; y >= 0; --y) {
            for (int x = 0; x < 5; ++x) {
                int d = 1;
                while (y + d < h && g[y + d][x] == 0) {
                    g[y + d][x] = g[y + d - 1][x];
                    g[y + d - 1][x] = 0;
                    ++d;
                }
            }
        }
        return;
    }

    vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);
    for (int y = h - 2; y >= 0; --y) {
        for (int d = 1; y + d < h; ++d) {
            int32_t *up_ptr = (int32_t *)&g[y + d - 1][0];
            int32_t *dn_ptr = (int32_t *)&g[y + d][0];

            vint32m4_t up = __riscv_vle32_v_i32m4(up_ptr, vl);
            vint32m4_t dn = __riscv_vle32_v_i32m4(dn_ptr, vl);

            vbool8_t m = __riscv_vmseq_vx_i32m4_b8(dn, 0, vl);

            __riscv_vse32_v_i32m4_m(m, dn_ptr, up, vl);
            __riscv_vse32_v_i32m4_m(m, up_ptr, vzero, vl);
        }
    }
}
