/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2010
 * Dataset record id: teacher::codenet_4904109993363d35_simple_seed::grounded_direct_v1
 * sample_id: codenet_4904109993363d35_simple_seed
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
int countScore(int h, const int *restrict stage, int emp) {
    int sum = 0;
    for (int i = 0; i < h * 5; ++i) {
        int v = stage[i];
        sum += (v != emp) ? v : 0;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int countScore(int h, const int *restrict stage, int emp)
{
    int n = h * 5;
    if (n <= 0) return 0;

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
    int sum = 0;

    int i = 0;
    for (; i + (int)vl <= n; i += (int)vl) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(stage + i), vl);
        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, emp, vl);
        vint32m1_t vsel = __riscv_vmerge_vxm_i32m1(v, 0, meq, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vsel, vl);
    }

    for (; i < n; ++i) {
        int v = stage[i];
        if (v != emp) sum += v;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    sum += (int)__riscv_vmv_x_s_i32m1_i32(vred);
    return sum;
}
