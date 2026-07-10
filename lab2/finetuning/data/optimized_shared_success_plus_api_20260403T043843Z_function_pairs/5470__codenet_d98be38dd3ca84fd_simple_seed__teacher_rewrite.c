/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5470
 * Dataset record id: teacher::codenet_d98be38dd3ca84fd_simple_seed::grounded_direct_v1
 * sample_id: codenet_d98be38dd3ca84fd_simple_seed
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
int simple_seed_search(int *map, int h, int w, int inh, int inw, const int *offsets) {
    int found = 0;
    if (inh >= 0 && inw >= 0 && inh < h && inw < w) {
        map[inh * w + inw] = 0;
        for (int i = 0; i < 8; ++i) {
            int nh = inh + offsets[i * 2];
            int nw = inw + offsets[i * 2 + 1];
            if (nh >= 0 && nw >= 0 && nh < h && nw < w) {
                found += (map[nh * w + nw] == 1);
            }
        }
    }
    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_search(int *map, int h, int w, int inh, int inw, const int *offsets)
{
    int found = 0;

    if (inh >= 0 && inw >= 0 && inh < h && inw < w) {
        map[inh * w + inw] = 0;

        int32_t vals[8];

        for (int i = 0; i < 8; ++i) {
            int nh = inh + offsets[i * 2];
            int nw = inw + offsets[i * 2 + 1];
            if (nh >= 0 && nw >= 0 && nh < h && nw < w) {
                vals[i] = (map[nh * w + nw] == 1);
            } else {
                vals[i] = 0;
            }
        }

        size_t vl = __riscv_vsetvl_e32m1(8);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)vals, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(v, vzero, vl);
        int32_t sum = 0;
        __riscv_vse32_v_i32m1(&sum, vred, 1);
        found = (int)sum;
    }

    return found;
}
