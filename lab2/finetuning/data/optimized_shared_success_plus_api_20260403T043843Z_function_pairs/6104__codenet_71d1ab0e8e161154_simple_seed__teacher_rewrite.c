/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6104
 * Dataset record id: teacher::codenet_71d1ab0e8e161154_simple_seed::whitelist_strict_v1
 * sample_id: codenet_71d1ab0e8e161154_simple_seed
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
void propagate_zero_up_once(int *map, int h, int w) {
    int n = h * w;
    for (int idx = 0; idx < n; ++idx) {
        if (map[idx] == 0) {
            if (idx >= w) {
                int tmp = map[idx - w];
                map[idx - w] = map[idx];
                map[idx] = tmp;
            } else {
                map[idx] = -1;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void propagate_zero_up_once(int *map, int h, int w)
{
    if (h <= 0 || w <= 0) return;

    int32_t *m = (int32_t *)map;

    {
        int c = 0;
        while (c < w) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - c));
            vint32m1_t vrow = __riscv_vle32_v_i32m1(m + c, vl);
            vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(vrow, 0, vl);
            vrow = __riscv_vmerge_vxm_i32m1(vrow, -1, mz, vl);
            __riscv_vse32_v_i32m1(m + c, vrow, vl);

            c += (int)vl;
        }
    }

    for (int r = 1; r < h; ++r) {
        int32_t *prev = m + (r - 1) * w;
        int32_t *curr = m + r * w;

        int c = 0;
        while (c < w) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - c));
            vint32m1_t vprev = __riscv_vle32_v_i32m1(prev + c, vl);
            vint32m1_t vcurr = __riscv_vle32_v_i32m1(curr + c, vl);
            vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(vcurr, 0, vl);

            vint32m1_t vprev_new = __riscv_vmerge_vxm_i32m1(vprev, 0, mz, vl);
            vint32m1_t vcurr_new = __riscv_vmerge_vvm_i32m1(vcurr, vprev, mz, vl);
            __riscv_vse32_v_i32m1(prev + c, vprev_new, vl);
            __riscv_vse32_v_i32m1(curr + c, vcurr_new, vl);

            c += (int)vl;
        }
    }
}
