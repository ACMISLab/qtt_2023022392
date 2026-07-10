/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0977
 * Dataset record id: teacher::codenet_20b358960629defe_simple_seed::grounded_direct_v1
 * sample_id: codenet_20b358960629defe_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
void add(int *data, int n, int k, int a){
    int idx = k + n - 1;
    int diff = a - data[idx];
    while (idx >= 0){
        data[idx] += diff;
        if (idx == 0){
            break;
        }
        idx = (idx - 1) / 2;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void add(int *data, int n, int k, int a)
{
    int idx = k + n - 1;
    int diff = a - data[idx];

    int idxs[64];
    int m = 0;

    int cur = idx;
    while (cur >= 0) {
        if (m >= 64) {
            cur = idx;
            while (cur >= 0) {
                data[cur] += diff;
                if (cur == 0) {
                    break;
                }
                cur = (cur - 1) / 2;
            }
            return;
        }
        idxs[m] = cur;
        m++;
        if (cur == 0) {
            break;
        }
        cur = (cur - 1) / 2;
    }

    int i = 0;
    while (i < m) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(m - i));
        vuint32m4_t vidx = __riscv_vle32_v_u32m4((const uint32_t *)(idxs + i), vl);
        vuint32m4_t voff = __riscv_vsll_vx_u32m4(vidx, 2, vl);
        vint32m4_t v = __riscv_vluxei32_v_i32m4((const int32_t *)data, voff, vl);
        v = __riscv_vadd_vx_i32m4(v, diff, vl);
        __riscv_vsuxei32_v_i32m4((int32_t *)data, voff, v, vl);
        i += (int)vl;
    }
}
