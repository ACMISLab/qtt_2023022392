/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0910
 * Dataset record id: teacher::codenet_1aeae7bad2ef0777_simple_seed::grounded_direct_v1
 * sample_id: codenet_1aeae7bad2ef0777_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int solve(const int *restrict c, int h, int w, void (*dfs)(int, int)) {
    if (h <= 0 || w <= 0) {
        return 0;
    }

    int sum = 0;
    const int n = h * w;
    for (int idx = 0; idx < n; ++idx) {
        const int i = idx / w;
        const int j = idx - i * w;
        const int is_one = (c[idx] == 1);
        sum += is_one;
        if (is_one) {
            dfs(j, i);
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *restrict c, int h, int w, void (*dfs)(int, int)) {
    if (h <= 0 || w <= 0) {
        return 0;
    }

    const int n = h * w;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    int idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));

        vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(c + idx), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vc, 1, vl);
        vint32m1_t vflags = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vflags, vl);

        vbool32_t mt = m;
        for (;;) {
            long pos = __riscv_vfirst_m_b32(mt, vl);
            if (pos < 0) {
                break;
            }
            int idxk = idx + (int)pos;
            int i = idxk / w;
            int j = idxk - i * w;
            dfs(j, i);

            vbool32_t first = __riscv_vmsof_m_b32(mt, vl);
            mt = __riscv_vmxor_mm_b32(mt, first, vl);
        }

        idx += (int)vl;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
