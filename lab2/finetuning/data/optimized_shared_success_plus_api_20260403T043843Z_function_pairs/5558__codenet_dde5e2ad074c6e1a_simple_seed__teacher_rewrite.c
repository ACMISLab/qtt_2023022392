/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5558
 * Dataset record id: teacher::codenet_dde5e2ad074c6e1a_simple_seed::grounded_direct_v1
 * sample_id: codenet_dde5e2ad074c6e1a_simple_seed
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
int has_run_len_at_least3_not_minus1(const int *restrict row, int W) {
    int found = 0;
    int l = 0;
    while (l < W) {
        int r = l;
        int v = row[l];
        while (v != -1 && r < W && row[r] == v) {
            ++r;
        }
        found |= (v != -1 && (r - l) >= 3);
        ++l;
    }
    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int has_run_len_at_least3_not_minus1(const int *restrict row, int W)
{
    if (W < 3) {
        return 0;
    }

    int i = 0;
    const int n = W - 2;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(row + i), vl);
        vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(row + i + 1), vl);
        vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(row + i + 2), vl);

        vbool32_t m = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
        m = __riscv_vmand_mm_b32(m, __riscv_vmseq_vv_i32m1_b32(va, vc, vl), vl);
        m = __riscv_vmand_mm_b32(m, __riscv_vmsne_vx_i32m1_b32(va, -1, vl), vl);

        if (__riscv_vfirst_m_b32(m, vl) >= 0) {
            return 1;
        }
        i += (int)vl;
    }
    return 0;
}
