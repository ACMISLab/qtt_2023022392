/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4187
 * Dataset record id: teacher::codenet_a0a37a0641860d24_simple_seed::grounded_direct_v1
 * sample_id: codenet_a0a37a0641860d24_simple_seed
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
long long simple_seed_shift_and_accumulate(int *restrict v, int width, int retu, int i, int right, long long rc) {
    int span = right - i + 1;
    if (span >= 3) {
        rc += (long long)span * (long long)v[retu * width + i];
        for (int r = retu; r > 0; --r) {
            int dst = r * width;
            int src = (r - 1) * width;
            for (int j = i; j <= right; ++j) {
                v[dst + j] = v[src + j];
            }
        }
        for (int j = i; j <= right; ++j) {
            v[j] = 0;
        }
    }
    return rc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long simple_seed_shift_and_accumulate(int *restrict v, int width, int retu, int i, int right, long long rc)
{
    int span = right - i + 1;
    if (span >= 3) {
        rc += (long long)span * (long long)v[retu * width + i];

        for (int r = retu; r > 0; --r) {
            int *dstp = v + r * width + i;
            int *srcp = v + (r - 1) * width + i;

            for (int j = 0; j < span;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - j));
                vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(srcp + j), vl);
                __riscv_vse32_v_i32m1((int32_t *)(dstp + j), vv, vl);
                j += (int)vl;
            }
        }

        {
            int *row0 = v + i;
            for (int j = 0; j < span;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - j));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(row0 + j), vz, vl);
                j += (int)vl;
            }
        }
    }
    return rc;
}
