/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6252
 * Dataset record id: teacher::codenet_cb690658739ec756_simple_seed::whitelist_strict_v1
 * sample_id: codenet_cb690658739ec756_simple_seed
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
int min_expr_from_array(int e, const int *y, int n) {
    int m = 1000000;
    for (int z = 0; z < n; ++z) {
        int yz = y[z];
        int r = e - z * z * z;
        int x = r - yz * yz;
        int v = x + yz + z;
        m = v < m ? v : m;
    }
    return m;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_expr_from_array(int e, const int *y, int n)
{
    const long long m_init = 1000000LL;
    if (n <= 0) return (int)m_init;

    const int32_t *y32 = (const int32_t *)(const void *)y;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vminv = __riscv_vmv_v_x_i64m2(m_init, vlmax);

    for (int z = 0; z < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - z));

        vint32m1_t vy = __riscv_vle32_v_i32m1(y32 + z, vl);

        vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
        vint32m1_t vid_i = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);
        vint32m1_t vz = __riscv_vadd_vx_i32m1(vid_i, z, vl);

        vint64m2_t vy64 = __riscv_vsext_vf2_i64m2(vy, vl);
        vint64m2_t vz64 = __riscv_vsext_vf2_i64m2(vz, vl);

        vint64m2_t vz2 = __riscv_vmul_vv_i64m2(vz64, vz64, vl);
        vint64m2_t vz3 = __riscv_vmul_vv_i64m2(vz2, vz64, vl);
        vint64m2_t vy2 = __riscv_vmul_vv_i64m2(vy64, vy64, vl);

        vint64m2_t vval = __riscv_vmv_v_x_i64m2((long long)e, vl);
        vval = __riscv_vsub_vv_i64m2(vval, vz3, vl);
        vval = __riscv_vsub_vv_i64m2(vval, vy2, vl);
        vval = __riscv_vadd_vv_i64m2(vval, vy64, vl);
        vval = __riscv_vadd_vv_i64m2(vval, vz64, vl);

        vminv = __riscv_vmin_vv_i64m2(vminv, vval, vl);
        z += (int)vl;
    }

    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(m_init, vlmax);
    vint64m1_t vred = __riscv_vredmin_vs_i64m2_i64m1(vminv, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i64m1_i64(vred);
}
