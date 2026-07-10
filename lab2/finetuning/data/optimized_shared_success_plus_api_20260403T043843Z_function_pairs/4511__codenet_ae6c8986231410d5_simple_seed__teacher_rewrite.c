/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4511
 * Dataset record id: teacher::codenet_ae6c8986231410d5_simple_seed::grounded_direct_v1
 * sample_id: codenet_ae6c8986231410d5_simple_seed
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
void nex(int *par, int len) {
    int k = 0;
    par[0] += 1;
    while (k + 1 < len && par[k] >= 2) {
        par[k] -= 2;
        par[k + 1] += 1;
        k++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void nex(int *par, int len)
{
    if (len <= 0) {
        return;
    }

    int idx = 0;
    while (idx < len && par[idx] >= 1) {
        idx++;
    }

    int last = len - 1;
    int inc_pos = (idx < last) ? idx : last;

    int i = 0;
    while (i < inc_pos) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(inc_pos - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(par + i), vl);
        v = __riscv_vadd_vx_i32m1(v, (int32_t)-1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(par + i), v, vl);
        i += (int)vl;
    }

    par[inc_pos] += 1;
}
