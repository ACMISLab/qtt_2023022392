/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0812
 * Dataset record id: teacher::codenet_11eb1911aec5e02f_simple_seed::grounded_direct_v1
 * sample_id: codenet_11eb1911aec5e02f_simple_seed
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
void init_distance_start(int w, int h, int sw, int sh, int inf, int *d) {
    for (int i = 1; i <= w; ++i) {
        int row = i * (h + 1);
        for (int j = 1; j <= h; ++j) {
            d[row + j] = inf;
        }
    }
    d[sw * (h + 1) + sh] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_distance_start(int w, int h, int sw, int sh, int inf, int *d)
{
    const int stride = h + 1;

    if (h > 0) {
        const size_t hlen = (size_t)h;
        const size_t vlmax = __riscv_vsetvl_e32m1(hlen);
        const vint32m1_t vinf_full = __riscv_vmv_v_x_i32m1((int32_t)inf, vlmax);

        for (int i = 1; i <= w; ++i) {
            int32_t *rowp = (int32_t *)(d + i * stride + 1);
            size_t j = 0;

            for (; j + vlmax <= hlen; j += vlmax) {
                __riscv_vse32_v_i32m1(rowp + j, vinf_full, vlmax);
            }

            if (j < hlen) {
                size_t vl = __riscv_vsetvl_e32m1(hlen - j);
                vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
                __riscv_vse32_v_i32m1(rowp + j, vinf, vl);
            }
        }
    }
    d[sw * stride + sh] = 0;
}
