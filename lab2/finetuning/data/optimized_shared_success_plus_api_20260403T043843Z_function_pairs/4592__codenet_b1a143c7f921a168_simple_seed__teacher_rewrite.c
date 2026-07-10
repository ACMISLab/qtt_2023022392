/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4592
 * Dataset record id: teacher::codenet_b1a143c7f921a168_simple_seed::grounded_direct_v1
 * sample_id: codenet_b1a143c7f921a168_simple_seed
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
int drop_column_values(int *restrict v_v, int rows, int cols, int j) {
    int drop_count = 0;
    if (!v_v || rows <= 0 || cols <= 0 || j < 0 || j >= cols) {
        return 0;
    }

    for (int i = rows - 1; i >= 0; --i) {
        int idx = i * cols + j;
        if (v_v[idx] == 0) {
            int above_idx = i - 1;
            int moved = 0;
            while (above_idx >= 0 && !moved) {
                int aidx = above_idx * cols + j;
                int above = v_v[aidx];
                int can_move = (above > 0);
                v_v[idx] = can_move ? above : v_v[idx];
                v_v[aidx] = can_move ? 0 : above;
                drop_count += can_move;
                moved = can_move;
                --above_idx;
            }
        }
    }

    return drop_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int drop_column_values(int *restrict v_v, int rows, int cols, int j)
{
    int drop_count = 0;
    if (!v_v || rows <= 0 || cols <= 0 || j < 0 || j >= cols) {
        return 0;
    }

    int32_t *base = (int32_t *)v_v;
    const ptrdiff_t stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);

    int src = rows - 1;
    for (int i = rows - 1; i >= 0; --i) {
        const int idx = i * cols + j;
        if (base[idx] != 0) {
            continue;
        }

        const int limit = i - 1;
        if (src > limit) {
            src = limit;
        }

        while (src >= 0) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)src + 1u);
            const int32_t *p = base + src * cols + j;
            vint32m1_t v = __riscv_vlse32_v_i32m1(p, -stride, vl);
            vbool32_t pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
            long first = __riscv_vfirst_m_b32(pos, vl);
            if (first < 0) {
                src -= (int)vl;
                continue;
            }

            const int found = src - (int)first;
            const int aidx = found * cols + j;
            base[idx] = base[aidx];
            base[aidx] = 0;
            drop_count += 1;
            src = found - 1;
            break;
        }
    }

    return drop_count;
}
