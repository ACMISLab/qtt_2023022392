/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5960
 * Dataset record id: teacher::codenet_ff836c6914d4d89f_simple_seed::grounded_direct_v1
 * sample_id: codenet_ff836c6914d4d89f_simple_seed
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
void init_seed_state(const int *ch, int i, int hw, int s_idx, int *d, int *g)
{
    g[0] = ch[(i + 1) * 2];
    g[1] = ch[(i + 1) * 2 + 1];
    for (int k = 0; k < hw; k++) {
        d[k] = 1000000000;
    }
    d[s_idx] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_seed_state(const int *ch, int i, int hw, int s_idx, int *d, int *g)
{
    int base = (i + 1) * 2;
    g[0] = ch[base];
    g[1] = ch[base + 1];

    int k = 0;
    while (k < hw) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(hw - k));
        vint32m1_t vfill = __riscv_vmv_v_x_i32m1((int32_t)1000000000, vl);
        __riscv_vse32_v_i32m1((int32_t *)(d + k), vfill, vl);
        k += (int)vl;
    }

    d[s_idx] = 0;
}
