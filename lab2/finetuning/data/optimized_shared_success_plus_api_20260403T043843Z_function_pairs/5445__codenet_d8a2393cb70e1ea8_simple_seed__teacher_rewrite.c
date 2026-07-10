/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5445
 * Dataset record id: teacher::codenet_d8a2393cb70e1ea8_simple_seed::grounded_direct_v1
 * sample_id: codenet_d8a2393cb70e1ea8_simple_seed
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
int calc(int m, int n, const int *f, const int *a) {
    int ans = 0;
    for (int i = 0; i < m; ++i) {
        int res = 0;
        for (int j = 0; j < n; ++j) {
            int v = a[j * m + i];
            res += f[j] ? !v : v;
        }
        ans += (res > n - res) ? res : (n - res);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc(int m, int n, const int *f, const int *a)
{
    if (m <= 0 || n <= 0) return 0;

    int res[m];

    for (int i = 0; i < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(res + i), vz, vl);
        i += (int)vl;
    }

    for (int j = 0; j < n; ++j) {
        int fj = (f[j] != 0);
        int base = j * m;

        for (int i = 0; i < m; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + base + i), vl);
            vint32m1_t vr = __riscv_vle32_v_i32m1((const int32_t *)(res + i), vl);

            if (!fj) {
                vr = __riscv_vadd_vv_i32m1(vr, va, vl);
            } else {
                vbool32_t meq0 = __riscv_vmseq_vx_i32m1_b32(va, 0, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vnot = __riscv_vmerge_vxm_i32m1(vzero, 1, meq0, vl);
                vr = __riscv_vadd_vv_i32m1(vr, vnot, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(res + i), vr, vl);
            i += (int)vl;
        }
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= m; i += (int)vlmax) {
        const size_t vl = vlmax;
        vint32m1_t vr = __riscv_vle32_v_i32m1((const int32_t *)(res + i), vl);
        vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        vint32m1_t vnr = __riscv_vsub_vv_i32m1(vn, vr, vl);
        vbool32_t mlt = __riscv_vmslt_vv_i32m1_b32(vr, vnr, vl);
        vint32m1_t vmax = __riscv_vmerge_vvm_i32m1(vr, vnr, mlt, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vmax, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int ans = __riscv_vmv_x_s_i32m1_i32(vsum);

    for (; i < m; ++i) {
        int r = res[i];
        int nr = n - r;
        ans += (r > nr) ? r : nr;
    }

    return ans;
}
