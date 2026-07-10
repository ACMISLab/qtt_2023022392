/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6703
 * Dataset record id: teacher::codenet_2dee3bd16f03b498_simple_seed::grounded_direct_v1
 * sample_id: codenet_2dee3bd16f03b498_simple_seed
 * split: val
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
int destroy(const int *table, int *done, int n) {
    int ans = 0;
    for (int i = 0; i + 2 < n; ++i) {
        int hit = (table[i] == table[i + 1]) && (table[i] == table[i + 2]);
        done[i] = hit;
        ans += hit;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int destroy(const int *table, int *done, int n)
{
    if (n <= 2)
        return 0;

    const int32_t *t = (const int32_t *)table;
    int32_t *d = (int32_t *)done;

    int i = 0;
    int limit = n - 2;

    size_t vl0 = __riscv_vsetvl_e32m1((size_t)limit);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl0);

    for (; i < limit;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));

        vint32m1_t v0 = __riscv_vle32_v_i32m1(t + i, vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1(t + i + 1, vl);
        vint32m1_t v2 = __riscv_vle32_v_i32m1(t + i + 2, vl);

        vbool32_t m01 = __riscv_vmseq_vv_i32m1_b32(v0, v1, vl);
        vbool32_t m02 = __riscv_vmseq_vv_i32m1_b32(v0, v2, vl);
        vbool32_t mhit = __riscv_vmand_mm_b32(m01, m02, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vh = __riscv_vmerge_vxm_i32m1(vzero, 1, mhit, vl);

        __riscv_vse32_v_i32m1(d + i, vh, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vh, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl0);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl0);
    int32_t ans = __riscv_vmv_x_s_i32m1_i32(vred);
    return (int)ans;
}
