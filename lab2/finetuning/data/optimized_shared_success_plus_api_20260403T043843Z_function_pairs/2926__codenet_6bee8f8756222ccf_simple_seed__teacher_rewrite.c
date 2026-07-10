/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2926
 * Dataset record id: teacher::codenet_6bee8f8756222ccf_simple_seed::grounded_direct_v1
 * sample_id: codenet_6bee8f8756222ccf_simple_seed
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
int erase_row_range(int *block, int cols, int row, int col, int range)
{
    int point = (row * cols + col) * range;
    for (int i = col; i < col + range; ++i) {
        int idx = row * cols + i;
        point += block[idx];
        block[idx] = 0;
    }
    return point;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int erase_row_range(int *block, int cols, int row, int col, int range)
{
    int base = row * cols + col;
    int point = base * range;

    if (range <= 0) {
        return point;
    }

    int32_t *p = (int32_t *)(block + base);
    int n = range;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; i += (int)vlmax) {
        size_t rem = (size_t)(n - i);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

        vint32m1_t v = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(p + i), vlmax);
        __riscv_vse32_v_i32m1_m(m, (int32_t *)(p + i), vzero, vlmax);
        vsum = __riscv_vadd_vv_i32m1_m(m, vsum, v, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    point += __riscv_vmv_x_s_i32m1_i32(vred);

    return point;
}
