/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1842
 * Dataset record id: teacher::codenet_421a50da61fa95f2_simple_seed::grounded_direct_v1
 * sample_id: codenet_421a50da61fa95f2_simple_seed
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
void clear_cell_and_neighbors(int h, int w, int i, int j, int *restrict field) {
    if (i < 0 || i >= h || j < 0 || j >= w) {
        return;
    }

    field[i * w + j] = 0;

    for (int t = 0; t < 9; ++t) {
        int ni = i + (t / 3) - 1;
        int nj = j + (t % 3) - 1;
        int in_bounds = (ni >= 0 && ni < h && nj >= 0 && nj < w);

        if (in_bounds) {
            int idx = ni * w + nj;
            int v = field[idx];
            field[idx] = (v == 1) ? 0 : v;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clear_cell_and_neighbors(int h, int w, int i, int j, int *restrict field)
{
    if (i < 0 || i >= h || j < 0 || j >= w) {
        return;
    }

    field[i * w + j] = 0;

    for (int di = -1; di <= 1; ++di) {
        int ni = i + di;
        if (ni < 0 || ni >= h) {
            continue;
        }

        int start = j - 1;
        if (start < 0) {
            start = 0;
        }
        int end = j + 1;
        if (end >= w) {
            end = w - 1;
        }

        int len = end - start + 1;
        int base = ni * w + start;
        size_t vl = __riscv_vsetvl_e32m1((size_t)len);

        vint32m1_t vec = __riscv_vle32_v_i32m1((const int32_t *)(field + base), vl);
        vbool32_t m_eq1 = __riscv_vmseq_vx_i32m1_b32(vec, 1, vl);
        vec = __riscv_vmerge_vxm_i32m1(vec, 0, m_eq1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(field + base), vec, vl);
    }
}
