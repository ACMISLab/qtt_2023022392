/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1509
 * Dataset record id: teacher::codenet_35fd679a02c7c0eb_simple_seed::grounded_direct_v1
 * sample_id: codenet_35fd679a02c7c0eb_simple_seed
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
int check(int a, int b, const int *nextx, const int *nexty, int n) {
    for (int i = 0; i < n; ++i) {
        if (nextx[i] == a && nexty[i] == b) {
            return 0;
        }
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check(int a, int b, const int *nextx, const int *nexty, int n)
{
    if (n <= 0) return 1;

    const int32_t *x = (const int32_t *)nextx;
    const int32_t *y = (const int32_t *)nexty;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1(x + i, vl);
        vint32m1_t vy = __riscv_vle32_v_i32m1(y + i, vl);

        vbool32_t mx = __riscv_vmseq_vx_i32m1_b32(vx, a, vl);
        vbool32_t my = __riscv_vmseq_vx_i32m1_b32(vy, b, vl);
        vbool32_t m = __riscv_vmand_mm_b32(mx, my, vl);

        long pos = __riscv_vfirst_m_b32(m, vl);
        if (pos >= 0) return 0;

        i += (int)vl;
    }

    return 1;
}
