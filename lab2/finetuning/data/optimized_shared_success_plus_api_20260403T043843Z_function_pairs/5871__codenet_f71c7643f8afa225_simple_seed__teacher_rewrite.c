/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5871
 * Dataset record id: teacher::codenet_f71c7643f8afa225_simple_seed::grounded_direct_v1
 * sample_id: codenet_f71c7643f8afa225_simple_seed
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
void apply_flag_row_flip(int R, int C, const int *F, int *G, unsigned int flag) {
    for (int i = 0; i < R * C; i++) {
        G[i] = F[i];
    }
    for (int y = 0; y < R; y++) {
        if (flag & (1u << y)) {
            for (int x = 0; x < C; x++) {
                int idx = y * C + x;
                G[idx] = !G[idx];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_flag_row_flip(int R, int C, const int *F, int *G, unsigned int flag)
{
    int n = R * C;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(F + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(G + i), v, vl);
        i += (int)vl;
    }

    for (int y = 0; y < R; ++y) {
        if (flag & (1u << y)) {
            int row = y * C;
            for (int x = 0; x < C; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(C - x));
                int32_t *gp = (int32_t *)(G + row + x);

                vint32m1_t vg = __riscv_vle32_v_i32m1(gp, vl);
                vbool32_t m_eq0 = __riscv_vmseq_vx_i32m1_b32(vg, 0, vl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vres = __riscv_vmerge_vvm_i32m1(vzero, vone, m_eq0, vl);

                __riscv_vse32_v_i32m1(gp, vres, vl);
                x += (int)vl;
            }
        }
    }
}
