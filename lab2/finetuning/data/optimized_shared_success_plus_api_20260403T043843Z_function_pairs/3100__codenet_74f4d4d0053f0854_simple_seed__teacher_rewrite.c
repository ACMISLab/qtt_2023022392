/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3100
 * Dataset record id: teacher::codenet_74f4d4d0053f0854_simple_seed::grounded_direct_v1
 * sample_id: codenet_74f4d4d0053f0854_simple_seed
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
void relax_step(int maxnum, int mn, int inf, const int *r, int *v, int *visit) {
    if (v[mn] == inf) return;
    visit[mn] = 1;
    int width = maxnum + 1;
    for (int i = 0; i <= maxnum; ++i) {
        int t = r[mn * width + i] + v[mn];
        if (t < v[i]) v[i] = t;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_step(int maxnum, int mn, int inf, const int *r, int *v, int *visit)
{
    if (v[mn] == inf) return;
    visit[mn] = 1;

    int width = maxnum + 1;
    int base = v[mn];

    const int *row = r + (size_t)mn * (size_t)width;

    int i = 0;
    while (i < width) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(width - i));

        vint32m1_t vr = __riscv_vle32_v_i32m1((const int32_t *)(row + i), vl);
        vint32m1_t vt = __riscv_vadd_vx_i32m1(vr, (int32_t)base, vl);

        vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(v + i), vl);
        vbool32_t m = __riscv_vmslt_vv_i32m1_b32(vt, vv, vl);
        vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vv, vt, m, vl);
        __riscv_vse32_v_i32m1((int32_t *)(v + i), vnew, vl);

        i += (int)vl;
    }
}
