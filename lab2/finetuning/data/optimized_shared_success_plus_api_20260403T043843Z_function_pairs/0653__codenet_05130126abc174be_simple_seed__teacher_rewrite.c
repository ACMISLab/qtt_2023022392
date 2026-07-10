/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0653
 * Dataset record id: teacher::codenet_05130126abc174be_simple_seed::grounded_direct_v1
 * sample_id: codenet_05130126abc174be_simple_seed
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
int find_last_pos(const int *v, int h, int w, int num) {
    int ret = -1;
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            if (v[i * w + j] == num) {
                ret = i * w + j;
            }
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_last_pos(const int *v, int h, int w, int num)
{
    if (h <= 0 || w <= 0) return -1;

    const int32_t *p = (const int32_t *)v;
    int idx = h * w - 1;

    while (idx >= 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)idx + 1);
        vint32m1_t vec =
            __riscv_vlse32_v_i32m1(p + idx, (ptrdiff_t)-(ptrdiff_t)sizeof(int32_t), vl);

        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vec, (int32_t)num, vl);
        long first = __riscv_vfirst_m_b32(m, vl);
        if (first >= 0) {
            return idx - (int)first;
        }
        idx -= (int)vl;
    }

    return -1;
}
