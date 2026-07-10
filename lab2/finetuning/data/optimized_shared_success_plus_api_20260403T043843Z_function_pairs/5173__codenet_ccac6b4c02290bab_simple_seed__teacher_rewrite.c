/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5173
 * Dataset record id: teacher::codenet_ccac6b4c02290bab_simple_seed::grounded_direct_v1
 * sample_id: codenet_ccac6b4c02290bab_simple_seed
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
int min_xyz_sum_candidates(const int *y_vals, const int *z_vals, int *scores, int n, int E) {
    int ans = 2147483647;
    for (int i = 0; i < n; ++i) {
        int y = y_vals[i];
        int z = z_vals[i];
        int yy = y * y;
        int zzz = z * z * z;
        int x = E - yy - zzz;
        int s = -1;
        if (x >= 0 && x + yy + zzz == E) {
            s = x + y + z;
        }
        scores[i] = s;
        if (s >= 0 && s < ans) {
            ans = s;
        }
    }
    return ans == 2147483647 ? -1 : ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_xyz_sum_candidates(const int *y_vals, const int *z_vals, int *scores, int n, int E)
{
    if (n <= 0) {
        return -1;
    }

    const int32_t kIntMax = 2147483647;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(kIntMax, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(y_vals + i), vl);
        vint32m1_t vz = __riscv_vle32_v_i32m1((const int32_t *)(z_vals + i), vl);

        vint32m1_t vyy = __riscv_vmul_vv_i32m1(vy, vy, vl);
        vint32m1_t vz2 = __riscv_vmul_vv_i32m1(vz, vz, vl);
        vint32m1_t vzzz = __riscv_vmul_vv_i32m1(vz2, vz, vl);

        vint32m1_t vE = __riscv_vmv_v_x_i32m1(E, vl);
        vint32m1_t vx = __riscv_vsub_vv_i32m1(vE, vyy, vl);
        vx = __riscv_vsub_vv_i32m1(vx, vzzz, vl);

        vint32m1_t vs = __riscv_vadd_vv_i32m1(vy, vz, vl);
        vs = __riscv_vadd_vv_i32m1(vs, vx, vl);

        vbool32_t m_x_ge0 = __riscv_vmsge_vx_i32m1_b32(vx, 0, vl);
        vint32m1_t vcheck = __riscv_vadd_vv_i32m1(vx, vyy, vl);
        vcheck = __riscv_vadd_vv_i32m1(vcheck, vzzz, vl);
        vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vcheck, E, vl);
        vbool32_t m_valid = __riscv_vmand_mm_b32(m_x_ge0, m_eq, vl);

        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(scores + i), vneg1, vl);
        __riscv_vse32_v_i32m1_m(m_valid, (int32_t *)(scores + i), vs, vl);

        vbool32_t m_s_ge0 = __riscv_vmsge_vx_i32m1_b32(vs, 0, vl);
        vbool32_t m_keep = __riscv_vmand_mm_b32(m_valid, m_s_ge0, vl);
        vmin = __riscv_vmin_vv_i32m1_m(m_keep, vmin, vs, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    int32_t minbuf[vlmax];
    __riscv_vse32_v_i32m1(minbuf, vmin, vlmax);

    int ans = kIntMax;
    for (size_t k = 0; k < vlmax; ++k) {
        if (minbuf[k] < ans) {
            ans = minbuf[k];
        }
    }

    return ans == kIntMax ? -1 : ans;
}
