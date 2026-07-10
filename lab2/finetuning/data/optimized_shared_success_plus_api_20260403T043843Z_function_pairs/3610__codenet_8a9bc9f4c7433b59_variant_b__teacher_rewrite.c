/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3610
 * Dataset record id: teacher::codenet_8a9bc9f4c7433b59_variant_b::grounded_direct_v1
 * sample_id: codenet_8a9bc9f4c7433b59_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
long long apply_grid_queries_even_neighborhood(
    int rows,
    int cols,
    int grid[rows][cols],
    const int queries[][3],
    int queriesSize,
    long long *trace
) {
    long long even_sum = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if ((grid[r][c] & 1) == 0) {
                even_sum += grid[r][c];
            }
        }
    }

    for (int i = 0; i < queriesSize; ++i) {
        int r = queries[i][0];
        int c = queries[i][1];
        int delta = queries[i][2];

        if (r < 0 || r >= rows || c < 0 || c >= cols) {
            trace[i] = even_sum;
            continue;
        }

        int old_val = grid[r][c];
        if ((old_val & 1) == 0) {
            even_sum -= old_val;
        }

        grid[r][c] = old_val + delta;

        if ((grid[r][c] & 1) == 0) {
            even_sum += grid[r][c];
        }

        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;
        int c0 = (c > 0) ? (c - 1) : c;
        int c1 = (c + 1 < cols) ? (c + 1) : c;

        long long local_even = 0;
        for (int rr = r0; rr <= r1; ++rr) {
            for (int cc = c0; cc <= c1; ++cc) {
                int v = grid[rr][cc];
                if ((v & 1) == 0) {
                    local_even += v;
                }
            }
        }

        trace[i] = even_sum + local_even;
    }

    return even_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long apply_grid_queries_even_neighborhood(int rows, int cols, int grid[rows][cols], const int queries[][3], int queriesSize, long long *trace)
{
    long long even_sum = 0;

    size_t vlmax = __riscv_vsetvl_e32mf2((size_t)-1);
    const int vlmax_i = (int)vlmax;
    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        const int32_t *row_ptr = (const int32_t *)grid[r];
        int c = 0;
        for (; c + vlmax_i <= cols; c += vlmax_i) {
            const size_t vl = vlmax;
            vint32mf2_t v = __riscv_vle32_v_i32mf2(row_ptr + c, vl);

            vint32mf2_t vlsb = __riscv_vand_vx_i32mf2(v, 1, vl);
            vbool64_t meven = __riscv_vmseq_vx_i32mf2_b64(vlsb, 0, vl);

            vint32mf2_t vzero32 = __riscv_vmv_v_x_i32mf2(0, vl);
            vint32mf2_t vfilt = __riscv_vmerge_vvm_i32mf2(vzero32, v, meven, vl);
            vint64m1_t v64 = __riscv_vsext_vf2_i64m1(vfilt, vl);
            vsum = __riscv_vadd_vv_i64m1(vsum, v64, vl);
        }

        for (; c < cols; ++c) {
            int x = row_ptr[c];
            if ((x & 1) == 0) {
                even_sum += (long long)x;
            }
        }
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero64, vlmax);
    int64_t vec_sum = 0;
    __riscv_vse64_v_i64m1(&vec_sum, vred, 1);
    even_sum += (long long)vec_sum;

    for (int i = 0; i < queriesSize; ++i) {
        int r = queries[i][0];
        int c = queries[i][1];
        int delta = queries[i][2];

        if (r < 0 || r >= rows || c < 0 || c >= cols) {
            trace[i] = even_sum;
            continue;
        }

        int old_val = grid[r][c];
        if ((old_val & 1) == 0) {
            even_sum -= old_val;
        }

        grid[r][c] = old_val + delta;

        if ((grid[r][c] & 1) == 0) {
            even_sum += grid[r][c];
        }

        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;
        int c0 = (c > 0) ? (c - 1) : c;
        int c1 = (c + 1 < cols) ? (c + 1) : c;

        long long local_even = 0;
        for (int rr = r0; rr <= r1; ++rr) {
            for (int cc = c0; cc <= c1; ++cc) {
                int vcell = grid[rr][cc];
                if ((vcell & 1) == 0) {
                    local_even += vcell;
                }
            }
        }

        trace[i] = even_sum + local_even;
    }

    return even_sum;
}
