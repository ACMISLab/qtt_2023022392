/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1152
 * Dataset record id: teacher::codenet_28c39055a3b247cb_simple_seed::grounded_direct_v1
 * sample_id: codenet_28c39055a3b247cb_simple_seed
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
int simple_seed(int x, int y, const int *rev, const int *m) {
    int tmp = 0;
    for (int i = 0; i < x; i++) {
        int xcnt = 0;
        for (int j = 0; j < y; j++) {
            xcnt += ((rev[j] != 0) != (m[j * x + i] != 0));
        }
        tmp += (xcnt < y - xcnt) ? (y - xcnt) : xcnt;
    }
    return tmp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int x, int y, const int *rev, const int *m)
{
    if (x <= 0 || y <= 0)
        return 0;

    const int32_t *rev32 = (const int32_t *)rev;
    const int32_t *m32 = (const int32_t *)m;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)x);
    vint32m1_t vy = __riscv_vmv_v_x_i32m1(y, vlmax);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < x; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(x - i));
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < y; j++) {
            const int32_t r_nz = (rev32[j] != 0);
            const int32_t *rowp = m32 + (size_t)j * (size_t)x + (size_t)i;

            vint32m1_t vm = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vm, 0, vl);
            vbool32_t mismatch = r_nz ? __riscv_vmnot_m_b32(m_nz, vl) : m_nz;

            vcnt = __riscv_vadd_vv_i32m1(vcnt, __riscv_vmerge_vxm_i32m1(vzero, 1, mismatch, vl), vl);
        }

        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vcnt, __riscv_vsub_vv_i32m1(vy, vcnt, vl), vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vmax, vl);

        i += (int)vl;
    }

    vint32m1_t vtmp =
        __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vtmp);
}
