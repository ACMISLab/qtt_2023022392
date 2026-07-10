/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3925
 * Dataset record id: teacher::codenet_95fc3a95fd14b813_simple_seed::grounded_direct_v1
 * sample_id: codenet_95fc3a95fd14b813_simple_seed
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
int min_xyz_sum_from_candidates(int e, const int *y_vals, const int *z_vals, int count) {
    int m = e;
    for (int i = 0; i < count; ++i) {
        int y = y_vals[i];
        int z = z_vals[i];
        int x = e - y * y - z * z * z;
        if (x >= 0) {
            int v = x + y + z;
            if (v < m) {
                m = v;
            }
        }
    }
    return m;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_xyz_sum_from_candidates(int e, const int *y_vals, const int *z_vals, int count)
{
    const int32_t *y = (const int32_t *)y_vals;
    const int32_t *z = (const int32_t *)z_vals;

    if (count <= 0) {
        return e;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vminv = __riscv_vmv_v_x_i32m1(INT32_MAX, vlmax);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        vint32m1_t vy = __riscv_vle32_v_i32m1(y + i, vl);
        vint32m1_t vz = __riscv_vle32_v_i32m1(z + i, vl);

        vint32m1_t vy2 = __riscv_vmul_vv_i32m1(vy, vy, vl);
        vint32m1_t vz2 = __riscv_vmul_vv_i32m1(vz, vz, vl);
        vint32m1_t vz3 = __riscv_vmul_vv_i32m1(vz2, vz, vl);

        vint32m1_t vev = __riscv_vmv_v_x_i32m1((int32_t)e, vl);
        vint32m1_t vt = __riscv_vsub_vv_i32m1(vev, vy2, vl);
        vint32m1_t vx = __riscv_vsub_vv_i32m1(vt, vz3, vl);

        vint32m1_t vv = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vx, vy, vl), vz, vl);
        vbool32_t x_neg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
        vv = __riscv_vmerge_vxm_i32m1(vv, INT32_MAX, x_neg, vl);
        vminv = __riscv_vmin_vv_i32m1_tu(vminv, vminv, vv, vl);

        i += (int)vl;
    }

    vint32m1_t vred_init = __riscv_vmv_v_x_i32m1(INT32_MAX, 1);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vminv, vred_init, vlmax);
    int m = __riscv_vmv_x_s_i32m1_i32(vred);
    return (m < e) ? m : e;
}
