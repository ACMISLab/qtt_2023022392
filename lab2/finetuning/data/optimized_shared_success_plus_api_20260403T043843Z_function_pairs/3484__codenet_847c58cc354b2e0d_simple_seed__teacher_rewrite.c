/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3484
 * Dataset record id: teacher::codenet_847c58cc354b2e0d_simple_seed::grounded_direct_v1
 * sample_id: codenet_847c58cc354b2e0d_simple_seed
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
int has_run_len_at_least_3(const int *restrict d, int cols, int i, int j) {
    if (cols <= 0 || j < 0 || j >= cols) {
        return 0;
    }

    int count = 0;
    int num = d[i * cols + j];
    int k = j;

    while (k < cols && num != 0 && d[i * cols + k] == num) {
        count++;
        k++;
    }

    return count >= 3;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int has_run_len_at_least_3(const int *restrict d, int cols, int i, int j)
{
    if (cols <= 0 || j < 0 || j >= cols) {
        return 0;
    }

    const int idx = i * cols + j;
    const int num = d[idx];
    if (num == 0) {
        return 0;
    }
    if (cols - j < 3) {
        return 0;
    }

    const int32_t *p = (const int32_t *)(d + idx);
    const size_t vl = __riscv_vsetvl_e32m1(3);
    vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
    vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)num, vl);
    return (__riscv_vcpop_m_b32(m, vl) == vl);
}
