/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0845
 * Dataset record id: teacher::codenet_13e892e209891bed_simple_seed::grounded_direct_v1
 * sample_id: codenet_13e892e209891bed_simple_seed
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
    int sum = 0;
    int n = h * w;
    for (int idx = 0; idx < n; ++idx) {
        int hit = (c[idx] == 1);
        sum += hit;
        if (hit) {
            dfs(idx % w, idx / w);
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *restrict c, int h, int w, void (*dfs)(int, int))
{
    int n = h * w;
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

    int idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(c + idx), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);

        vcount = __riscv_vadd_vx_i32m1_m(m, vcount, 1, vl);

        for (vbool32_t todo = m;;) {
            long pos = __riscv_vfirst_m_b32(todo, vl);
            if (pos < 0) {
                break;
            }
            int t = idx + (int)pos;
            dfs(t % w, t / w);

            vbool32_t first = __riscv_vmsof_m_b32(todo, vl);
            todo = __riscv_vmxor_mm_b32(todo, first, vl);
        }

        idx += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
