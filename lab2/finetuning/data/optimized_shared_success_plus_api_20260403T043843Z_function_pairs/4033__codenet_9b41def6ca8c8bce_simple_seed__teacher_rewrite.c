/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4033
 * Dataset record id: teacher::codenet_9b41def6ca8c8bce_simple_seed::grounded_direct_v1
 * sample_id: codenet_9b41def6ca8c8bce_simple_seed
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
int find_next_cell_simple(const int *mp, int h, int w, int cnt, int *d) {
    int n = h * w;
    int i = 0;
    if (n <= 0) {
        return -1;
    }
    while (i < n) {
        d[i] = 0;
        ++i;
    }
    i = 0;
    while (i < n) {
        if (mp[i] == cnt + 1) {
            d[i] = 1;
            return i;
        }
        ++i;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_next_cell_simple(const int *mp, int h, int w, int cnt, int *d)
{
    int n = h * w;
    int i = 0;
    if (n <= 0) {
        return -1;
    }

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(d + i), z, vl);
        i += (int)vl;
    }

    const int target = cnt + 1;
    i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(mp + i), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, target, vl);
        long pos = __riscv_vfirst_m_b32(m, vl);
        if (pos >= 0) {
            int idx = i + (int)pos;
            d[idx] = 1;
            return idx;
        }
        i += (int)vl;
    }

    return -1;
}
