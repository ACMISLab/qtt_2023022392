/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1986
 * Dataset record id: teacher::codenet_47b6b4fd9ba57294_simple_seed::grounded_direct_v1
 * sample_id: codenet_47b6b4fd9ba57294_simple_seed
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
int update_mmin_simple(const int *e_arr, const int *y_arr, const int *z_arr, int n, int mmin) {
    for (int i = 0; i < n; ++i) {
        int e = e_arr[i];
        int y = y_arr[i];
        int z = z_arr[i];
        int x = e - z * z * z - y * y;
        int sum = x + y + z;
        if (e != 0 && x >= 0 && sum < mmin) {
            mmin = sum;
        }
    }
    return mmin;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_mmin_simple(const int *e_arr, const int *y_arr, const int *z_arr, int n, int mmin)
{
    if (n <= 0) {
        return mmin;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(mmin, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t ve = __riscv_vle32_v_i32m1((const int32_t *)(e_arr + i), vl);
        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(y_arr + i), vl);
        vint32m1_t vz = __riscv_vle32_v_i32m1((const int32_t *)(z_arr + i), vl);

        vint32m1_t vz2 = __riscv_vmul_vv_i32m1(vz, vz, vl);
        vint32m1_t vz3 = __riscv_vmul_vv_i32m1(vz2, vz, vl);
        vint32m1_t vy2 = __riscv_vmul_vv_i32m1(vy, vy, vl);

        vint32m1_t vx = __riscv_vsub_vv_i32m1(ve, vz3, vl);
        vx = __riscv_vsub_vv_i32m1(vx, vy2, vl);

        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vx, vy, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vz, vl);

        vbool32_t me = __riscv_vmsne_vx_i32m1_b32(ve, 0, vl);
        vbool32_t mx = __riscv_vmsge_vx_i32m1_b32(vx, 0, vl);
        vbool32_t m = __riscv_vmand_mm_b32(me, mx, vl);

        vint32m1_t vmin2 = __riscv_vmin_vv_i32m1(vmin, vsum, vl);
        vmin = __riscv_vmerge_vvm_i32m1(vmin, vmin2, m, vl);

        i += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(mmin, vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);
    int out = __riscv_vmv_x_s_i32m1_i32(vred);

    return out;
}
