/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6081
 * Dataset record id: teacher::codenet_5c533be5bbf8fc73_simple_seed::whitelist_strict_v1
 * sample_id: codenet_5c533be5bbf8fc73_simple_seed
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
int simple_seed_min(const int *z_arr, const int *y_arr, int n, int e) {
    int m = e;
    for (int i = 0; i < n; ++i) {
        int z = z_arr[i];
        int y = y_arr[i];
        int r = e - z * z * z;
        int x = r - y * y;
        int v = x + y + z;
        if (r >= 0 && x >= 0 && v < m) {
            m = v;
        }
    }
    return m;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_min(const int *z_arr, const int *y_arr, int n, int e)
{
    const int32_t *z32 = (const int32_t *)z_arr;
    const int32_t *y32 = (const int32_t *)y_arr;

    if (n <= 0) {
        return e;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vmin_acc = __riscv_vmv_v_x_i32m1(e, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vz = __riscv_vle32_v_i32m1(z32 + i, vl);
        vint32m1_t vy = __riscv_vle32_v_i32m1(y32 + i, vl);

        vint32m1_t zz = __riscv_vmul_vv_i32m1(vz, vz, vl);
        vint32m1_t zzz = __riscv_vmul_vv_i32m1(zz, vz, vl);
        vint32m1_t yy = __riscv_vmul_vv_i32m1(vy, vy, vl);

        vint32m1_t ve = __riscv_vmv_v_x_i32m1(e, vl);
        vint32m1_t vr = __riscv_vsub_vv_i32m1(ve, zzz, vl);
        vint32m1_t vx = __riscv_vsub_vv_i32m1(vr, yy, vl);

        vint32m1_t vv = __riscv_vadd_vv_i32m1(vx, vy, vl);
        vv = __riscv_vadd_vv_i32m1(vv, vz, vl);

        vbool32_t mr = __riscv_vmsge_vx_i32m1_b32(vr, 0, vl);
        vbool32_t mx = __riscv_vmsge_vx_i32m1_b32(vx, 0, vl);
        vbool32_t mcond = __riscv_vmand_mm_b32(mr, mx, vl);

        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(ve, vv, mcond, vl);
        vmin_acc = __riscv_vmin_vv_i32m1_tu(vmin_acc, vmin_acc, vsel, vl);

        i += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(e, 1);
    vint32m1_t vres = __riscv_vredmin_vs_i32m1_i32m1(vmin_acc, vinit, vlmax);
    int m;
    __riscv_vse32_v_i32m1((int32_t *)&m, vres, 1);
    return m;
}
