/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4815
 * Dataset record id: teacher::codenet_bba9908d95d9f152_simple_seed::grounded_direct_v1
 * sample_id: codenet_bba9908d95d9f152_simple_seed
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
int simple_seed_min_sum(const int *y_arr, const int *z_arr, int n, int E)
{
    int min = E;
    for (int i = 0; i < n; ++i) {
        int y = y_arr[i];
        int z = z_arr[i];
        int x = E - z * z * z - y * y;
        int s = x + y + z;
        if (x >= 0 && s < min) {
            min = s;
        }
    }
    return min;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_min_sum(const int *y_arr, const int *z_arr, int n, int E)
{
    if (n <= 0) {
        return E;
    }

    const size_t n_sz = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e32m1(n_sz);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    const vint32m1_t vE = __riscv_vmv_v_x_i32m1(E, vlmax);
    vint32m1_t vmin = vE;

    for (size_t i = 0; i < n_sz; i += vlmax) {
        const size_t remaining = n_sz - i;
        const vbool32_t m_act = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        vint32m1_t vy = __riscv_vle32_v_i32m1_m(m_act, (const int32_t *)(y_arr + i), vlmax);
        vint32m1_t vz = __riscv_vle32_v_i32m1_m(m_act, (const int32_t *)(z_arr + i), vlmax);

        vint32m1_t vz2 = __riscv_vmul_vv_i32m1(vz, vz, vlmax);
        vint32m1_t vz3 = __riscv_vmul_vv_i32m1(vz2, vz, vlmax);
        vint32m1_t vy2 = __riscv_vmul_vv_i32m1(vy, vy, vlmax);

        vint32m1_t vx = __riscv_vsub_vv_i32m1(vE, vz3, vlmax);
        vx = __riscv_vsub_vv_i32m1(vx, vy2, vlmax);

        vint32m1_t vs = __riscv_vadd_vv_i32m1(vx, vy, vlmax);
        vs = __riscv_vadd_vv_i32m1(vs, vz, vlmax);

        const vbool32_t m_x_nonneg = __riscv_vmsge_vx_i32m1_b32(vx, 0, vlmax);
        const vbool32_t m_valid = __riscv_vmand_mm_b32(m_act, m_x_nonneg, vlmax);
        const vint32m1_t vs_valid = __riscv_vmerge_vvm_i32m1(vE, vs, m_valid, vlmax);

        vmin = __riscv_vmin_vv_i32m1(vmin, vs_valid, vlmax);
    }

    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vE, vlmax);
    int32_t out[1];
    __riscv_vse32_v_i32m1(out, vred, 1);
    return (int)out[0];
}
