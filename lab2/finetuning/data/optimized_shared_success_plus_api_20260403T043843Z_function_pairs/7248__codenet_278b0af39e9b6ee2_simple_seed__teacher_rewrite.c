/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7248
 * Dataset record id: teacher::codenet_278b0af39e9b6ee2_simple_seed::grounded_direct_v1
 * sample_id: codenet_278b0af39e9b6ee2_simple_seed
 * split: test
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
void clean(int W, int H, _Bool visited[W][H], int d[W][H]) {
    for (int i = 0; i < W; ++i) {
        for (int j = 0; j < H; ++j) {
            visited[i][j] = 0;
            d[i][j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clean(int W, int H, _Bool visited[W][H], int d[W][H])
{
    for (int i = 0; i < W; ++i) {
        uint8_t *vrow = (uint8_t *)visited[i];
        size_t vrem = (size_t)H;
        size_t vj = 0;
        while (vrem) {
            size_t vl = __riscv_vsetvl_e8m1(vrem);
            vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vse8_v_u8m1(vrow + vj, vz, vl);
            vj += vl;
            vrem -= vl;
        }

        int32_t *row = (int32_t *)d[i];
        size_t remaining = (size_t)H;
        size_t j = 0;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(row + j, vz, vl);
            j += vl;
            remaining -= vl;
        }
    }
}
