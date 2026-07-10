/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6803
 * Dataset record id: teacher::codenet_52288c49b6145586_simple_seed::grounded_direct_v1
 * sample_id: codenet_52288c49b6145586_simple_seed
 * split: val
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
int min_xyz_sum_equal_e(const int *x_arr, const int *y_arr, const int *z_arr, int n, int E) {
    int ans = E;
    for (int i = 0; i < n; ++i) {
        int x = x_arr[i];
        int y = y_arr[i];
        int z = z_arr[i];
        int poly = x + y * y + z * z * z;
        int s = x + y + z;
        int candidate = (poly == E) ? s : ans;
        ans = (candidate < ans) ? candidate : ans;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_xyz_sum_equal_e(const int *x_arr, const int *y_arr, const int *z_arr, int n, int E) {
    int ans = E;
    if (n <= 0) return ans;

    const int32_t E32 = (int32_t)E;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vmin_acc = __riscv_vmv_v_x_i32m1(E32, vlmax);

    size_t i = 0;
    for (; i + vlmax <= (size_t)n; i += vlmax) {
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x_arr + i), vlmax);
        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(y_arr + i), vlmax);
        vint32m1_t vz = __riscv_vle32_v_i32m1((const int32_t *)(z_arr + i), vlmax);

        vint32m1_t vy2 = __riscv_vmul_vv_i32m1(vy, vy, vlmax);
        vint32m1_t vz2 = __riscv_vmul_vv_i32m1(vz, vz, vlmax);
        vint32m1_t vz3 = __riscv_vmul_vv_i32m1(vz2, vz, vlmax);

        vint32m1_t vpoly = __riscv_vadd_vv_i32m1(vx, vy2, vlmax);
        vpoly = __riscv_vadd_vv_i32m1(vpoly, vz3, vlmax);

        vint32m1_t vs = __riscv_vadd_vv_i32m1(vx, vy, vlmax);
        vs = __riscv_vadd_vv_i32m1(vs, vz, vlmax);

        vbool32_t m_ne = __riscv_vmsne_vx_i32m1_b32(vpoly, E32, vlmax);
        vint32m1_t vcand = __riscv_vmerge_vxm_i32m1(vs, E32, m_ne, vlmax);
        vmin_acc = __riscv_vmin_vv_i32m1(vmin_acc, vcand, vlmax);
    }

    if (i < (size_t)n) {
        const size_t rem = (size_t)n - i;
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vbool32_t m_act = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);

        vint32m1_t vx = __riscv_vle32_v_i32m1_m(m_act, (const int32_t *)(x_arr + i), vlmax);
        vint32m1_t vy = __riscv_vle32_v_i32m1_m(m_act, (const int32_t *)(y_arr + i), vlmax);
        vint32m1_t vz = __riscv_vle32_v_i32m1_m(m_act, (const int32_t *)(z_arr + i), vlmax);

        vint32m1_t vy2 = __riscv_vmul_vv_i32m1(vy, vy, vlmax);
        vint32m1_t vz2 = __riscv_vmul_vv_i32m1(vz, vz, vlmax);
        vint32m1_t vz3 = __riscv_vmul_vv_i32m1(vz2, vz, vlmax);

        vint32m1_t vpoly = __riscv_vadd_vv_i32m1(vx, vy2, vlmax);
        vpoly = __riscv_vadd_vv_i32m1(vpoly, vz3, vlmax);

        vint32m1_t vs = __riscv_vadd_vv_i32m1(vx, vy, vlmax);
        vs = __riscv_vadd_vv_i32m1(vs, vz, vlmax);

        vbool32_t m_ne = __riscv_vmsne_vx_i32m1_b32(vpoly, E32, vlmax);
        vint32m1_t vcand = __riscv_vmerge_vxm_i32m1(vs, E32, m_ne, vlmax);
        vint32m1_t vmin_new = __riscv_vmin_vv_i32m1(vmin_acc, vcand, vlmax);
        vmin_acc = __riscv_vmerge_vvm_i32m1(vmin_acc, vmin_new, m_act, vlmax);
    }

    vint32m1_t vE = __riscv_vmv_v_x_i32m1(E32, vlmax);
    vint32m1_t vmin = __riscv_vredmin_vs_i32m1_i32m1(vmin_acc, vE, vlmax);
    int32_t out = E32;
    __riscv_vse32_v_i32m1(&out, vmin, 1);
    ans = (int)out;
    return ans;
}
