/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6313
 * Dataset record id: teacher::codenet_30f3543be813d4d5_simple_seed::skeleton_first_v1
 * sample_id: codenet_30f3543be813d4d5_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int count_flip_best(const int *flag, const int *grid, int rows, int cols){
    int total = 0;
    for(int c = 0; c < cols; ++c){
        int match = 0;
        for(int r = 0; r < rows; ++r){
            int cell = *(grid + r * cols + c);
            if((flag[r] ^ cell) == 0){
                ++match;
            }
        }
        total += (match * 2 >= rows) ? match : (rows - match);
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_flip_best(const int *flag, const int *grid, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) return 0;

    const int32_t *flag32 = (const int32_t *)flag;
    const int32_t *grid32 = (const int32_t *)grid;

    int total = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = vzero;
    vint32m1_t vrows = __riscv_vmv_v_x_i32m1((int32_t)rows, vlmax);

    for (int c = 0; c < cols; c += (int)vlmax) {
        int rem = cols - c;
        vbool32_t m_tail = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)rem, vlmax);

        vint32m1_t match = vzero;
        for (int r = 0; r < rows; ++r) {
            const int32_t *rowp = grid32 + (size_t)r * (size_t)cols + (size_t)c;
            vint32m1_t cells = __riscv_vle32_v_i32m1_m(m_tail, rowp, vlmax);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(cells, flag32[r], vlmax);
            meq = __riscv_vmand_mm_b32(meq, m_tail, vlmax);
            vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, meq, vlmax);
            match = __riscv_vadd_vv_i32m1_m(m_tail, match, inc, vlmax);
        }

        vint32m1_t rows_minus_match = __riscv_vsub_vv_i32m1(vrows, match, vlmax);
        vint32m1_t best = __riscv_vmax_vv_i32m1(match, rows_minus_match, vlmax);
        vsum = __riscv_vadd_vv_i32m1_m(m_tail, vsum, best, vlmax);
    }

    vint32m1_t vtot = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    __riscv_vse32_v_i32m1((int32_t *)&total, vtot, 1);

    return total;
}
