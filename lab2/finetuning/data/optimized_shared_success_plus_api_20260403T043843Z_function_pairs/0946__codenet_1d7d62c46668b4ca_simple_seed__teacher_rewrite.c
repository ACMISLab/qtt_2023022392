/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0946
 * Dataset record id: teacher::codenet_1d7d62c46668b4ca_simple_seed::grounded_direct_v1
 * sample_id: codenet_1d7d62c46668b4ca_simple_seed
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
int has_run_len_at_least3_col(const int p[restrict static 5][5], int i, int l) {
    int r = l + 1;
    int keep_scanning = 1;

    while (r < 5 && keep_scanning) {
        keep_scanning = (p[r][i] == p[r - 1][i]);
        r += keep_scanning;
    }

    if (r - l < 3) {
        return 0;
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int has_run_len_at_least3_col(const int p[restrict static 5][5], int i, int l)
{
    if (l > 2) {
        return 0;
    }

    const int32_t *base0 = (const int32_t *)(const void *)&p[l][i];
    const int32_t *base1 = (const int32_t *)(const void *)&p[l + 1][i];
    ptrdiff_t stride = (ptrdiff_t)(5 * sizeof(int32_t));

    size_t vl = __riscv_vsetvl_e32m1(2);
    vint32m1_t v0 = __riscv_vlse32_v_i32m1(base0, stride, vl);
    vint32m1_t v1 = __riscv_vlse32_v_i32m1(base1, stride, vl);
    vbool32_t eq = __riscv_vmseq_vv_i32m1_b32(v0, v1, vl);

    return (__riscv_vcpop_m_b32(eq, vl) == 2) ? 1 : 0;
}
