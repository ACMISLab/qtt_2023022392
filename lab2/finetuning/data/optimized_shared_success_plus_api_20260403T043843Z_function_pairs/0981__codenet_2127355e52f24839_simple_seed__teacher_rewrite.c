/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0981
 * Dataset record id: teacher::codenet_2127355e52f24839_simple_seed::grounded_direct_v1
 * sample_id: codenet_2127355e52f24839_simple_seed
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
int simple_seed(const int *a, int n, int R)
{
    int k = 1;
    for (int i = 0; i < R; ++i) {
        k <<= 1;
    }
    --k;
    int max_sum = 0;
    int sum = 0;
    int limit = k + 1;
    if (limit > n) {
        limit = n;
    }
    for (int i = 0; i < limit; ++i) {
        sum += a[i];
        if (sum > max_sum) {
            max_sum = sum;
        }
    }
    return max_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *a, int n, int R)
{
    int k = 1;
    for (int i = 0; i < R; ++i) {
        k <<= 1;
    }
    --k;

    int limit = k + 1;
    if (limit > n) {
        limit = n;
    }
    if (limit <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)limit);
    vint32m1_t vmax_vec = __riscv_vmv_v_x_i32m1(0, vlmax);

    int32_t running_sum = 0;
    int i = 0;
    while (i < limit) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);

        vint32m1_t ps = v;
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero, ps, off, vl);
            ps = __riscv_vadd_vv_i32m1(ps, shifted, vl);
        }

        if (running_sum != 0) {
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(running_sum, vl);
            ps = __riscv_vadd_vv_i32m1(ps, vsum, vl);
        }

        vmax_vec = __riscv_vmax_vv_i32m1(vmax_vec, ps, vl);

        vint32m1_t lastv = __riscv_vslidedown_vx_i32m1(ps, vl - 1, vl);
        int32_t last[1];
        __riscv_vse32_v_i32m1(last, lastv, 1);
        running_sum = last[0];

        i += (int)vl;
    }

    size_t vlred = __riscv_vsetvl_e32m1((size_t)limit);
    int32_t max_lanes[vlred];
    __riscv_vse32_v_i32m1(max_lanes, vmax_vec, vlred);

    int max_sum = 0;
    for (size_t j = 0; j < vlred; ++j) {
        int v = (int)max_lanes[j];
        if (v > max_sum) {
            max_sum = v;
        }
    }
    return max_sum;
}
