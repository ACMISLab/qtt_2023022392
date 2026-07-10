/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0942
 * Dataset record id: teacher::codenet_1d4983f47c8c1415_simple_seed::grounded_direct_v1
 * sample_id: codenet_1d4983f47c8c1415_simple_seed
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
int count_majority_column_ones(int r, int c, const int board[r][c]) {
    int res = 0;
    for (int cc = 0; cc < c; cc++) {
        int c_cnt = 0;
        for (int rr = 0; rr < r; rr++) {
            if (board[rr][cc] == 1) {
                c_cnt++;
            }
        }
        if (c_cnt > r / 2) {
            res += c_cnt;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_majority_column_ones(int r, int c, const int board[r][c])
{
    if (r <= 0 || c <= 0) return 0;

    int res = 0;
    int half = r / 2;

    for (int cc0 = 0; cc0 < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - cc0));
        if (vl == 0) break;

        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

        for (int rr = 0; rr < r; rr++) {
            const int32_t *rowp = (const int32_t *)&board[rr][cc0];
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(m, vcnt, 1, vl);
        }

        vbool32_t m_majority = __riscv_vmsgt_vx_i32m1_b32(vcnt, half, vl);
        vint32m1_t vsel = __riscv_vmv_v_x_i32m1(0, vl);
        vsel = __riscv_vadd_vv_i32m1_m(m_majority, vsel, vcnt, vl);

        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vsel, __riscv_vmv_v_x_i32m1(0, vl), vl);
        res += __riscv_vmv_x_s_i32m1_i32(vsum);

        cc0 += (int)vl;
    }

    return res;
}
