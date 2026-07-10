/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3511
 * Dataset record id: teacher::codenet_8626c10abe038ba6_simple_seed::grounded_direct_v1
 * sample_id: codenet_8626c10abe038ba6_simple_seed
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
long long simple_seed_update_shift(int *restrict v, int width, int retu, int i, int right, long long rc) {
    if (right - i + 1 >= 3) {
        rc += (long long)(right - i + 1) * v[retu * width + i];
        for (int rRetu = retu; rRetu >= 0; --rRetu) {
            int base = rRetu * width;
            for (int j = i; j <= right; ++j) {
                v[base + j] = (rRetu == 0) ? 0 : v[(rRetu - 1) * width + j];
            }
        }
    }
    return rc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long simple_seed_update_shift(int *restrict v, int width, int retu, int i, int right, long long rc)
{
    int len = right - i + 1;
    if (len >= 3) {
        rc += (long long)len * (long long)v[retu * width + i];

        for (int rRetu = retu; rRetu >= 0; --rRetu) {
            int base = rRetu * width;
            size_t remaining = (size_t)len;

            if (rRetu == 0) {
                int *dst = v + base + i;
                while (remaining) {
                    size_t vl = __riscv_vsetvl_e32m1(remaining);
                    vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vse32_v_i32m1((int32_t *)dst, vz, vl);
                    dst += vl;
                    remaining -= vl;
                }
            } else {
                int prev_base = (rRetu - 1) * width;
                const int *src = v + prev_base + i;
                int *dst = v + base + i;
                while (remaining) {
                    size_t vl = __riscv_vsetvl_e32m1(remaining);
                    vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)src, vl);
                    __riscv_vse32_v_i32m1((int32_t *)dst, vs, vl);
                    src += vl;
                    dst += vl;
                    remaining -= vl;
                }
            }
        }
    }

    return rc;
}
