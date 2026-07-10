/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5909
 * Dataset record id: teacher::codenet_fb1f6f5858622e79_simple_seed::grounded_direct_v1
 * sample_id: codenet_fb1f6f5858622e79_simple_seed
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
void backfill_zero_elements(int *restrict arr, const int *restrict m, int cols, int idx2) {
    int i = 0;
    while (i < cols) {
        int idx = idx2;
        if (arr[i] == 0) {
            while (m[idx * cols + i] == 0 && idx != 0) {
                --idx;
            }
            arr[i] = m[idx * cols + i];
        }
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void backfill_zero_elements(int *restrict arr, const int *restrict m, int cols, int idx2)
{
    if (cols <= 0) return;

    int32_t *arr32 = (int32_t *)arr;
    const int32_t *m32 = (const int32_t *)m;

    for (int i = 0; i < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - i));

        vint32m1_t vres = __riscv_vle32_v_i32m1(arr32 + i, vl);
        vbool32_t pending = __riscv_vmseq_vx_i32m1_b32(vres, 0, vl);

        const int32_t *m_base = m32 + i;
        for (int idx = idx2; idx > 0; --idx) {
            vint32m1_t vrow = __riscv_vle32_v_i32m1(m_base + (ptrdiff_t)idx * cols, vl);
            vres = __riscv_vmerge_vvm_i32m1(vres, vrow, pending, vl);
            pending = __riscv_vmseq_vx_i32m1_b32(vres, 0, vl);
        }

        vint32m1_t vrow0 = __riscv_vle32_v_i32m1(m_base, vl);
        vres = __riscv_vmerge_vvm_i32m1(vres, vrow0, pending, vl);

        __riscv_vse32_v_i32m1(arr32 + i, vres, vl);
        i += (int)vl;
    }
}
