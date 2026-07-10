/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5312
 * Dataset record id: teacher::codenet_d321658254b6a912_simple_seed::grounded_direct_v1
 * sample_id: codenet_d321658254b6a912_simple_seed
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
int find_start_and_bfs(int m, int n, const char a[m][n], int d[m][n], int used[m][n], int (*bfs)(int, int)) {
    int si = -1;
    int sj = -1;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            d[i][j] = -1;
            used[i][j] = 0;
            if (si < 0 && a[i][j] == 'S') {
                si = i;
                sj = j;
            }
        }
    }
    if (si >= 0) {
        return bfs(si, sj);
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_start_and_bfs(int m, int n, const char a[m][n], int d[m][n], int used[m][n], int (*bfs)(int, int)) {
    if (m <= 0 || n <= 0) {
        return -1;
    }

    const size_t total = (size_t)m * (size_t)n;

    int si = -1;
    int sj = -1;
    {
        const uint8_t *ap = (const uint8_t *)&a[0][0];
        for (size_t idx = 0; idx < total; ) {
            size_t vl = __riscv_vsetvl_e8m1(total - idx);
            vuint8m1_t va = __riscv_vle8_v_u8m1(ap + idx, vl);
            vbool8_t mS = __riscv_vmseq_vx_u8m1_b8(va, (uint8_t)'S', vl);
            long pos = __riscv_vfirst_m_b8(mS, vl);
            if (pos >= 0) {
                size_t sidx = idx + (size_t)pos;
                si = (int)(sidx / (size_t)n);
                sj = (int)(sidx % (size_t)n);
                break;
            }
            idx += vl;
        }
    }

    {
        int *dp = &d[0][0];
        int *up = &used[0][0];
        for (size_t idx = 0; idx < total; ) {
            size_t vl = __riscv_vsetvl_e32m1(total - idx);
            __riscv_vse32_v_i32m1(dp + idx, __riscv_vmv_v_x_i32m1(-1, vl), vl);
            __riscv_vse32_v_i32m1(up + idx, __riscv_vmv_v_x_i32m1(0, vl), vl);
            idx += vl;
        }
    }

    return (si >= 0) ? bfs(si, sj) : -1;
}
