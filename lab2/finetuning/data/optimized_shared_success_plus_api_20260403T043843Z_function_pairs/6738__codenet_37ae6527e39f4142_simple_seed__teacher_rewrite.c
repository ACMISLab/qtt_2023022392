/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6738
 * Dataset record id: teacher::codenet_37ae6527e39f4142_simple_seed::grounded_direct_v1
 * sample_id: codenet_37ae6527e39f4142_simple_seed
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
void compute_seed_values(const int *y, const int *m, const int *d, int *out, int n) {
    for (int i = 0; i < n; ++i) {
        int mi = m[i];
        int res;
        if (y[i] % 3 == 0) {
            res = (mi - 1) * 20;
        } else {
            int t = mi > 1 ? mi : 1;
            res = (t / 2) * 20 + ((t - 1) / 2) * 19;
        }
        out[i] = res + d[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_seed_values(const int *y, const int *m, const int *d, int *out, int n)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(y + i), vl);
        vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(m + i), vl);
        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(d + i), vl);

        vint32m1_t vrem = __riscv_vrem_vx_i32m1(vy, 3, vl);
        vbool32_t mask_div3 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);

        vint32m1_t vif = __riscv_vmul_vx_i32m1(vm, 20, vl);
        vif = __riscv_vadd_vx_i32m1(vif, -20, vl);

        vint32m1_t vt = __riscv_vmax_vx_i32m1(vm, 1, vl);
        vint32m1_t va = __riscv_vsra_vx_i32m1(vt, 1, vl);
        vint32m1_t vt1 = __riscv_vadd_vx_i32m1(vt, -1, vl);
        vint32m1_t vb = __riscv_vsra_vx_i32m1(vt1, 1, vl);

        vint32m1_t velse = __riscv_vmul_vx_i32m1(va, 20, vl);
        velse = __riscv_vadd_vv_i32m1(velse, __riscv_vmul_vx_i32m1(vb, 19, vl), vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vif, velse, vl);
        vint32m1_t vres = __riscv_vadd_vv_i32m1_m(mask_div3, velse, vdiff, vl);
        vres = __riscv_vadd_vv_i32m1(vres, vd, vl);

        __riscv_vse32_v_i32m1((int32_t *)(out + i), vres, vl);
        i += (int)vl;
    }
}
