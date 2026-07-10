/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4977
 * Dataset record id: teacher::codenet_c2d0a9738dbb76a7_simple_seed::grounded_direct_v1
 * sample_id: codenet_c2d0a9738dbb76a7_simple_seed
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
int process_row_shift5(int i, const int *restrict f, int *restrict v) {
    int ans = 0;
    for (int j = 0; j < 5; ++j) {
        const int idx = i * 5 + j;
        const int take = (f[idx] == 1);
        const int vij = v[idx];
        ans += take ? vij : 0;

        for (int k = i; k > 0; --k) {
            const int dst = k * 5 + j;
            const int src = (k - 1) * 5 + j;
            const int old_dst = v[dst];
            v[dst] = take ? v[src] : old_dst;
        }

        v[j] = take ? -1 : v[j];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int process_row_shift5(int i, const int *restrict f, int *restrict v)
{
    const int base = i * 5;
    const int t0 = (f[base + 0] == 1);
    const int t1 = (f[base + 1] == 1);
    const int t2 = (f[base + 2] == 1);
    const int t3 = (f[base + 3] == 1);
    const int t4 = (f[base + 4] == 1);
    const int any_take = t0 | t1 | t2 | t3 | t4;
    if (!any_take) return 0;

    const size_t vl = __riscv_vsetvl_e32m1(5);
    const vint32m1_t vf = __riscv_vle32_v_i32m1((const int32_t *)(f + base), vl);
    const vbool32_t m_take = __riscv_vmseq_vx_i32m1_b32(vf, 1, vl);

    const vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(v + base), vl);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vmask01 = __riscv_vadc_vxm_i32m1(vzero, 0, m_take, vl);
    const vint32m1_t vsel = __riscv_vmul_vv_i32m1(vrow, vmask01, vl);
    const vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vsel, vzero, vl);
    const int ans = __riscv_vmv_x_s_i32m1_i32(vsum);

    for (int k = i; k > 0; --k) {
        const vint32m1_t vsrc =
            __riscv_vle32_v_i32m1((const int32_t *)(v + (k - 1) * 5), vl);
        __riscv_vse32_v_i32m1_m(m_take, (int32_t *)(v + k * 5), vsrc, vl);
    }

    const vint32m1_t vminus1 = __riscv_vmv_v_x_i32m1(-1, vl);
    __riscv_vse32_v_i32m1_m(m_take, (int32_t *)v, vminus1, vl);

    return ans;
}
