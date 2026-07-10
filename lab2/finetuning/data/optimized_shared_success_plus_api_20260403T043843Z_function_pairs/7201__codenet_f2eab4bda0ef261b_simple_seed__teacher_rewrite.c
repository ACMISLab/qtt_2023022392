/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7201
 * Dataset record id: teacher::codenet_f2eab4bda0ef261b_simple_seed::whitelist_strict_v1
 * sample_id: codenet_f2eab4bda0ef261b_simple_seed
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
int add_pair_sum_if_absent(int a, int b, int *t, int *cnt, int capacity) {
    int v = a + b;
    int found = 0;
    for (int i = 0; i < *cnt; ++i) {
        found += (t[i] == v);
    }
    if (found == 0 && *cnt < capacity) {
        t[*cnt] = v;
        *cnt = *cnt + 1;
        return 1;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int add_pair_sum_if_absent(int a, int b, int *t, int *cnt, int capacity)
{
    int v = a + b;
    int n = *cnt;
    int found = 0;

    if (n > 0) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vacc = vzero;

        for (size_t i = 0; i < (size_t)n; i += vlmax) {
            const size_t rem = (size_t)n - i;
            const vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);

            const vint32m1_t vt = __riscv_vle32_v_i32m1_m(active, (const int32_t *)(t + i), vlmax);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vt, v, vlmax);
            meq = __riscv_vmand_mm_b32(meq, active, vlmax);

            const vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, meq, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vlmax);
        }

        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        found = __riscv_vmv_x_s_i32m1_i32(vred);
    }

    if (found == 0 && n < capacity) {
        t[n] = v;
        *cnt = n + 1;
        return 1;
    }
    return 0;
}
