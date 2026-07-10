/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1198
 * Dataset record id: teacher::codenet_2abaa964e57b310a_simple_seed::grounded_direct_v1
 * sample_id: codenet_2abaa964e57b310a_simple_seed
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
int update_min_filtered(const int *src, int *dst, int n, int odd) {
    int ret = 2147483647;
    for (int i = 0; i < n; ++i) {
        int x = src[i];
        int keep = (!odd) || (x & 1);
        int y = keep ? (x + 1) : 2147483647;
        dst[i] = y;
        ret = y < ret ? y : ret;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_min_filtered(const int *src, int *dst, int n, int odd)
{
    if (n <= 0) {
        return 2147483647;
    }

    int i = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(2147483647, vlmax);

    if (!odd) {
        for (; i < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(src + i), vl);
            vint32m1_t vy = __riscv_vadd_vx_i32m1(vx, 1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + i), vy, vl);
            vmin = __riscv_vmin_vv_i32m1(vmin, vy, vl);

            i += (int)vl;
        }
        vint32m1_t init = __riscv_vmv_v_x_i32m1(2147483647, vlmax);
        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, init, vlmax);
        return __riscv_vmv_x_s_i32m1_i32(vred);
    }

    for (; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(src + i), vl);
        vint32m1_t va = __riscv_vadd_vx_i32m1(vx, 1, vl);
        vint32m1_t vkeep = __riscv_vand_vx_i32m1(vx, 1, vl);
        vint32m1_t vmask = __riscv_vneg_v_i32m1(vkeep, vl);
        vint32m1_t vmax = __riscv_vmv_v_x_i32m1(2147483647, vl);
        vint32m1_t vaxorb = __riscv_vxor_vv_i32m1(va, vmax, vl);
        vint32m1_t vsel = __riscv_vand_vv_i32m1(vaxorb, vmask, vl);
        vint32m1_t vy = __riscv_vxor_vv_i32m1(vmax, vsel, vl);

        __riscv_vse32_v_i32m1((int32_t *)(dst + i), vy, vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, vy, vl);

        i += (int)vl;
    }

    vint32m1_t init = __riscv_vmv_v_x_i32m1(2147483647, vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, init, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
