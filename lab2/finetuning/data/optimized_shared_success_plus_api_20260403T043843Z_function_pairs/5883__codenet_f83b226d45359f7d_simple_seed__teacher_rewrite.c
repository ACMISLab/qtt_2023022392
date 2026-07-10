/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5883
 * Dataset record id: teacher::codenet_f83b226d45359f7d_simple_seed::grounded_direct_v1
 * sample_id: codenet_f83b226d45359f7d_simple_seed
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
int update_next_and_append(int *a, int n, int h, int l, int ans[3]) {
    int a_nex = h - l;
    for (int i = 0; i < n; ++i) {
        int match = (a[i] == a_nex);
        ans[0] = match ? i : ans[0];
        ans[1] = match ? a_nex : ans[1];
        ans[2] = match ? (n - i) : ans[2];
    }
    a[n] = a_nex;
    return n + 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_next_and_append(int *a, int n, int h, int l, int ans[3])
{
    int a_nex = h - l;
    int last_i = -1;

    if (n > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        int32_t idx_buf[(int)vlmax];
        for (size_t k = 0; k < vlmax; ++k) idx_buf[k] = (int32_t)k;
        vint32m1_t vbest = __riscv_vmv_v_x_i32m1(-1, vlmax);

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(va, (int32_t)a_nex, vl);

            vint32m1_t vidx = __riscv_vle32_v_i32m1(idx_buf, vl);
            vidx = __riscv_vadd_vx_i32m1(vidx, (int32_t)i, vl);

            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vneg1, vidx, m, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, vsel, vl);

            i += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(-1, vlmax);
        vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vbest, vinit, vlmax);

        int32_t tmp = -1;
        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        __riscv_vse32_v_i32m1(&tmp, vred, vl1);
        last_i = (int)tmp;
    }

    if (last_i >= 0) {
        ans[0] = last_i;
        ans[1] = a_nex;
        ans[2] = n - last_i;
    }

    a[n] = a_nex;
    return n + 1;
}
