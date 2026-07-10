/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3208
 * Dataset record id: teacher::codenet_7976b7c2e9e3c205_simple_seed::grounded_direct_v1
 * sample_id: codenet_7976b7c2e9e3c205_simple_seed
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
void find_next_cell(int W, int H, const int field[W][H], int *gx, int *gy, int *sy) {
    *sy = *gy;
    int target = field[*gx][*gy] + 1;

    for (int i = 0; i < W; ++i) {
        for (int j = 0; j < H; ++j) {
            if (field[i][j] == target) {
                *gx = i;
                *gy = j;
                return;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void find_next_cell(int W, int H, const int field[W][H], int *gx, int *gy, int *sy)
{
    *sy = *gy;
    int target = field[*gx][*gy] + 1;

    for (int i = 0; i < W; ++i) {
        int j = 0;
        while (j < H) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(H - j));
            const int32_t *rowp = (const int32_t *)&field[i][j];

            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, target, vl);
            long first = __riscv_vfirst_m_b32(m, vl);
            if (first >= 0) {
                *gx = i;
                *gy = j + (int)first;
                return;
            }

            j += (int)vl;
        }
    }
}
