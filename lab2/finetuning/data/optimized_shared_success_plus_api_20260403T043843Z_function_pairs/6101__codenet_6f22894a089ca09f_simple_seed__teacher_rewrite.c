/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6101
 * Dataset record id: teacher::codenet_6f22894a089ca09f_simple_seed::whitelist_strict_v1
 * sample_id: codenet_6f22894a089ca09f_simple_seed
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
void mark_composite_positions(char *p, int n, int i) {
    int j = 3 * i;
    while (j < n) {
        char v = p[j];
        p[j] = (v == '1') ? '0' : v;
        j += 2 * i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composite_positions(char *p, int n, int i)
{
    int j = 3 * i;
    const int step = 2 * i;

    while (j < n) {
        int rem_bytes = n - j;
        size_t rem = ((size_t)rem_bytes + (size_t)step - 1u) / (size_t)step;
        size_t vl = __riscv_vsetvl_e8m1(rem);

        uint8_t *base = (uint8_t *)(p + j);
        vuint8m1_t v = __riscv_vlse8_v_u8m1(base, (ptrdiff_t)step, vl);
        vbool8_t m1 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'1', vl);
        vuint8m1_t v0 = __riscv_vmv_v_x_u8m1((uint8_t)'0', vl);
        vuint8m1_t vout = __riscv_vmerge_vvm_u8m1(v, v0, m1, vl);
        __riscv_vsse8_v_u8m1(base, (ptrdiff_t)step, vout, vl);

        j += (int)(vl * (size_t)step);
    }
}
