/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5717
 * Dataset record id: teacher::codenet_e9e9d8e3d0633b17_simple_seed::grounded_direct_v1
 * sample_id: codenet_e9e9d8e3d0633b17_simple_seed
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
int clear_cells_and_count_up_neighbors(int *field, int rows, int cols, const int *x, const int *y, int n) {
    int count = 0;

    for (int i = 0; i < n; ++i) {
        int xi = x[i];
        int yi = y[i];
        if (xi >= 0 && xi < rows && yi >= 0 && yi < cols) {
            field[xi * cols + yi] = 0;
            ++count;
        }
    }

    for (int i = 0; i < n; ++i) {
        int xi = x[i];
        int yi = y[i];
        int up = xi - 1;
        if (up >= 0 && yi >= 0 && yi < cols && field[up * cols + yi] == 1) {
            ++count;
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_cells_and_count_up_neighbors(int *field, int rows, int cols, const int *x, const int *y, int n)
{
    int32_t *field32 = (int32_t *)field;
    const int32_t *x32 = (const int32_t *)x;
    const int32_t *y32 = (const int32_t *)y;

    if (n <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const int vstep = (int)vlmax;
    const int vec_n = (vstep > 0) ? (n - (n % vstep)) : 0;

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

    // Pass 1: clear valid cells to 0 and count them.
    vint32m1_t vcnt1 = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int i = 0; i < vec_n; i += vstep) {
        const vint32m1_t vx = __riscv_vle32_v_i32m1(x32 + i, vlmax);
        const vint32m1_t vy = __riscv_vle32_v_i32m1(y32 + i, vlmax);

        const vbool32_t mx_ge0 = __riscv_vmsge_vx_i32m1_b32(vx, 0, vlmax);
        const vbool32_t mx_lt = __riscv_vmslt_vx_i32m1_b32(vx, rows, vlmax);
        const vbool32_t my_ge0 = __riscv_vmsge_vx_i32m1_b32(vy, 0, vlmax);
        const vbool32_t my_lt = __riscv_vmslt_vx_i32m1_b32(vy, cols, vlmax);

        vbool32_t m_valid = __riscv_vmand_mm_b32(mx_ge0, mx_lt, vlmax);
        m_valid = __riscv_vmand_mm_b32(m_valid, my_ge0, vlmax);
        m_valid = __riscv_vmand_mm_b32(m_valid, my_lt, vlmax);

        const vuint32m1_t ux = __riscv_vreinterpret_v_i32m1_u32m1(vx);
        const vuint32m1_t uy = __riscv_vreinterpret_v_i32m1_u32m1(vy);
        const vuint32m1_t idx =
            __riscv_vadd_vv_u32m1(__riscv_vmul_vx_u32m1(ux, (uint32_t)cols, vlmax), uy, vlmax);
        const vuint32m1_t off = __riscv_vsll_vx_u32m1(idx, 2, vlmax);

        __riscv_vsuxei32_v_i32m1_m(m_valid, field32, off, vzero, vlmax);
        vcnt1 = __riscv_vadd_vv_i32m1_m(m_valid, vcnt1, vone, vlmax);
    }

    int count = 0;
    {
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vcnt1, vzero, vlmax);
        int32_t tmp;
        __riscv_vse32_v_i32m1(&tmp, red, (size_t)1);
        count += (int)tmp;
    }
    for (int i = vec_n; i < n; ++i) {
        int xi = x[i];
        int yi = y[i];
        if (xi >= 0 && xi < rows && yi >= 0 && yi < cols) {
            field[xi * cols + yi] = 0;
            ++count;
        }
    }

    // Pass 2: count cells whose "up" neighbor is 1.
    vint32m1_t vcnt2 = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int i = 0; i < vec_n; i += vstep) {
        const vint32m1_t vx = __riscv_vle32_v_i32m1(x32 + i, vlmax);
        const vint32m1_t vy = __riscv_vle32_v_i32m1(y32 + i, vlmax);

        const vint32m1_t vup = __riscv_vadd_vx_i32m1(vx, -1, vlmax);
        const vbool32_t mup_ge0 = __riscv_vmsge_vx_i32m1_b32(vup, 0, vlmax);
        const vbool32_t my_ge0 = __riscv_vmsge_vx_i32m1_b32(vy, 0, vlmax);
        const vbool32_t my_lt = __riscv_vmslt_vx_i32m1_b32(vy, cols, vlmax);

        vbool32_t m = __riscv_vmand_mm_b32(mup_ge0, my_ge0, vlmax);
        m = __riscv_vmand_mm_b32(m, my_lt, vlmax);

        const vuint32m1_t uup = __riscv_vreinterpret_v_i32m1_u32m1(vup);
        const vuint32m1_t uy = __riscv_vreinterpret_v_i32m1_u32m1(vy);
        const vuint32m1_t idx =
            __riscv_vadd_vv_u32m1(__riscv_vmul_vx_u32m1(uup, (uint32_t)cols, vlmax), uy, vlmax);
        const vuint32m1_t off = __riscv_vsll_vx_u32m1(idx, 2, vlmax);

        const vint32m1_t vcell = __riscv_vluxei32_v_i32m1_m(m, field32, off, vlmax);
        const vbool32_t meq1 = __riscv_vmseq_vx_i32m1_b32(vcell, 1, vlmax);
        const vbool32_t m_cnt = __riscv_vmand_mm_b32(m, meq1, vlmax);
        vcnt2 = __riscv_vadd_vv_i32m1_m(m_cnt, vcnt2, vone, vlmax);
    }

    {
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vcnt2, vzero, vlmax);
        int32_t tmp;
        __riscv_vse32_v_i32m1(&tmp, red, (size_t)1);
        count += (int)tmp;
    }
    for (int i = vec_n; i < n; ++i) {
        int xi = x[i];
        int yi = y[i];
        int up = xi - 1;
        if (up >= 0 && yi >= 0 && yi < cols && field[up * cols + yi] == 1) {
            ++count;
        }
    }

    return count;
}
