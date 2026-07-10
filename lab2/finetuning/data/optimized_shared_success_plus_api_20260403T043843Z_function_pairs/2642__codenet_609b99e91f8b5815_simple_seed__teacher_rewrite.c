/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2642
 * Dataset record id: teacher::codenet_609b99e91f8b5815_simple_seed::grounded_direct_v1
 * sample_id: codenet_609b99e91f8b5815_simple_seed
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
int relax_linear_cells(const char *map, int *d, int n, int inf) {
    int i = 1;
    while (i < n) {
        if (map[i] != 'X' && d[i] == inf && d[i - 1] != inf) d[i] = d[i - 1] + 1;
        ++i;
    }
    return d[n - 1];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_linear_cells(const char *map, int *d, int n, int inf)
{
    int i = 1;
    while (i < n) {
        if (map[i] == 'X' || d[i] != inf || d[i - 1] == inf) {
            ++i;
            continue;
        }

        int base = d[i - 1];
        int end = i + 1;
        while (end < n && map[end] != 'X' && d[end] == inf) {
            ++end;
        }

        int k = i;
        int32_t start = (int32_t)(base + 1);
        while (k < end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - k));
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vint32m1_t idx = __riscv_vreinterpret_v_u32m1_i32m1(vid);
            vint32m1_t vout = __riscv_vadd_vx_i32m1(idx, start, vl);
            __riscv_vse32_v_i32m1((int32_t *)(d + k), vout, vl);
            k += (int)vl;
            start += (int32_t)vl;
        }

        i = end;
    }

    return d[n - 1];
}
