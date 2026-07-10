/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1033
 * Dataset record id: teacher::codenet_24bf5d486ecf9be8_simple_seed::grounded_direct_v1
 * sample_id: codenet_24bf5d486ecf9be8_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int simple_seed_rle_row(const int *restrict p, int w, int *restrict values, int *restrict counts)
{
    if (w <= 0) return 0;

    int k = 0;
    values[0] = p[0];
    counts[0] = 1;

    for (int i = 1; i < w; ++i) {
        if (values[k] != p[i]) {
            ++k;
            values[k] = p[i];
            counts[k] = 1;
        } else {
            counts[k] += 1;
        }
    }

    return k + 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_rle_row(const int *restrict p, int w, int *restrict values, int *restrict counts)
{
    if (w <= 0) return 0;

    int k = 0;
    int cur = p[0];
    values[0] = cur;
    counts[0] = 1;

    int i = 1;
    while (i < w) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(w - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(p + i), vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, (int32_t)cur, vl);

        long first = __riscv_vfirst_m_b32(m, vl);
        if (first < 0) {
            counts[k] += (int)vl;
            i += (int)vl;
            continue;
        }

        counts[k] += (int)first;
        i += (int)first;

        cur = p[i];
        ++k;
        values[k] = cur;
        counts[k] = 1;
        ++i;
    }

    return k + 1;
}
