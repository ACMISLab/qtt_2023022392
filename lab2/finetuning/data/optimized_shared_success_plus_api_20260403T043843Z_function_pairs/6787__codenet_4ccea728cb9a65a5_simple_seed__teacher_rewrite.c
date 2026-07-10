/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6787
 * Dataset record id: teacher::codenet_4ccea728cb9a65a5_simple_seed::grounded_direct_v1
 * sample_id: codenet_4ccea728cb9a65a5_simple_seed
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
int finalize_column_vote_score(int x, int n, int m, const int *ex, int ans) {
    if (x != n) {
        return ans;
    }
    int total = 0;
    for (int col = 0; col < m; ++col) {
        int zeros = 0;
        for (int row = 0; row < n; ++row) {
            if (*(ex + row * m + col) == 0) {
                ++zeros;
            }
        }
        int ones = n - zeros;
        total += (zeros > ones) ? zeros : ones;
    }
    return (total > ans) ? total : ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int finalize_column_vote_score(int x, int n, int m, const int *ex, int ans)
{
    if (x != n) {
        return ans;
    }

    int total = 0;
    if (n <= 0 || m <= 0) {
        return (total > ans) ? total : ans;
    }

    int zeros_counts[m];
    for (int c = 0; c < m; ++c) {
        zeros_counts[c] = 0;
    }

    for (int row = 0; row < n; ++row) {
        const int *rowp = ex + row * m;
        for (int col = 0; col < m; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - col));
            const int32_t *p = (const int32_t *)(rowp + col);
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vint32m1_t vcnt = __riscv_vle32_v_i32m1((const int32_t *)(zeros_counts + col), vl);
            vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(mz, vcnt, 1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(zeros_counts + col), vcnt, vl);
            col += (int)vl;
        }
    }

    for (int col = 0; col < m; ++col) {
        int zeros = zeros_counts[col];
        int ones = n - zeros;
        total += (zeros > ones) ? zeros : ones;
    }

    return (total > ans) ? total : ans;
}
