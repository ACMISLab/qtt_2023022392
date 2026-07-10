/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5604
 * Dataset record id: teacher::codenet_e1c598d4be577910_simple_seed::grounded_direct_v1
 * sample_id: codenet_e1c598d4be577910_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void find_next_cell(int *gx, int *gy, const int *field, int W, int H) {
    int target = field[(*gx) * H + (*gy)] + 1;
    for (int i = 0; i < W; ++i) {
        for (int j = 0; j < H; ++j) {
            if (field[i * H + j] == target) {
                *gx = i;
                *gy = j;
                return;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void find_next_cell(int *gx, int *gy, const int *field, int W, int H)
{
    int target = field[(*gx) * H + (*gy)] + 1;

    for (int i = 0; i < W; ++i) {
        const int *row = field + i * H;
        int j = 0;

        while (j < H) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(H - j));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + j), vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)target, vl);
            long idx = __riscv_vfirst_m_b32(m, vl);
            if (idx >= 0) {
                *gx = i;
                *gy = j + (int)idx;
                return;
            }

            j += (int)vl;
        }
    }
}
