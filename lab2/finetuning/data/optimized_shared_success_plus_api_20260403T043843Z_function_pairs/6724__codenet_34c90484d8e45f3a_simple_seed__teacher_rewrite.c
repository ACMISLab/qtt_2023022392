/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6724
 * Dataset record id: teacher::codenet_34c90484d8e45f3a_simple_seed::grounded_direct_v1
 * sample_id: codenet_34c90484d8e45f3a_simple_seed
 * split: val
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
int simple_seed(const int *a, const int *f, int n, int m) {
    int ans = 0;
    for (int i = 0; i < m; i++) {
        int res = 0;
        for (int j = 0; j < n; j++) {
            int v = a[j * m + i];
            if (f[j]) {
                res += !v;
            } else {
                res += v;
            }
        }
        ans += (res > (n - res)) ? res : (n - res);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *a, const int *f, int n, int m)
{
    int ans = 0;
    for (int i = 0; i < m; ++i) {
        size_t vl_red = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl_red);

        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));

            const int32_t *pa = (const int32_t *)(a + (size_t)j * (size_t)m + (size_t)i);
            vint32m1_t va = __riscv_vlse32_v_i32m1(pa, (long)((size_t)m * sizeof(int32_t)), vl);
            vint32m1_t vf = __riscv_vle32_v_i32m1((const int32_t *)(f + j), vl);

            vbool32_t mf = __riscv_vmsne_vx_i32m1_b32(vf, 0, vl);
            vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(va, 0, vl);

            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t viz = __riscv_vmerge_vvm_i32m1(v0, v1, mz, vl);
            vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(va, viz, mf, vl);

            vsum = __riscv_vadd_vv_i32m1(vsum, vsel, vl);
            j += (int)vl;
        }

        __riscv_vsetvl_e32m1((size_t)n);
        vl_red = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl_red);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, z, vl_red);
        int res = __riscv_vmv_x_s_i32m1_i32(vred);

        int other = n - res;
        ans += (res > other) ? res : other;
    }
    return ans;
}
