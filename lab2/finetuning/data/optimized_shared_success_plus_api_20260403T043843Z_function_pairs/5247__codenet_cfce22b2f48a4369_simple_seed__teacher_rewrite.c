/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5247
 * Dataset record id: teacher::codenet_cfce22b2f48a4369_simple_seed::grounded_direct_v1
 * sample_id: codenet_cfce22b2f48a4369_simple_seed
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
int toff(const int *tax_values, int n, int v) {
    int ans = -1;
    for (int i = 1; i < n; ++i) {
        int cur = *(tax_values + i);
        int prev = *(tax_values + i - 1);
        int take = (ans < 0) && (cur > v) && (prev == v);
        ans = take ? (i - 1) : ans;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int toff(const int *tax_values, int n, int v)
{
    if (n <= 1) return -1;

    const int32_t *base = (const int32_t *)tax_values;

    for (int i = 1; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vcur = __riscv_vle32_v_i32m1(base + i, vl);
        vint32m1_t vprev = __riscv_vle32_v_i32m1(base + (i - 1), vl);

        vbool32_t m1 = __riscv_vmsgt_vx_i32m1_b32(vcur, (int32_t)v, vl);
        vbool32_t m2 = __riscv_vmseq_vx_i32m1_b32(vprev, (int32_t)v, vl);
        vbool32_t mm = __riscv_vmand_mm_b32(m1, m2, vl);

        long pos = __riscv_vfirst_m_b32(mm, vl);
        if (pos >= 0) {
            return (i + (int)pos - 1);
        }

        i += (int)vl;
    }

    return -1;
}
