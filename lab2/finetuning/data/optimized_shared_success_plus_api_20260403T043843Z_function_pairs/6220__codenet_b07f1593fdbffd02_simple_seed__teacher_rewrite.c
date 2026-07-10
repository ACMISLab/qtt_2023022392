/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6220
 * Dataset record id: teacher::codenet_b07f1593fdbffd02_simple_seed::whitelist_strict_v1
 * sample_id: codenet_b07f1593fdbffd02_simple_seed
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
void compute_run_len3(const int *board, int cols, int y, int cur, int *out_len) {
    int x = 0;
    while (x <= 2) {
        int len = 0;
        while (cur != 0 && (x + len) < cols && cur == board[y * cols + x + len]) {
            ++len;
        }
        out_len[x] = len;
        ++x;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_run_len3(const int *board, int cols, int y, int cur, int *out_len)
{
    if (cols <= 0 || cur == 0) {
        out_len[0] = 0;
        out_len[1] = 0;
        out_len[2] = 0;
        return;
    }

    const int32_t *row = (const int32_t *)board + (size_t)y * (size_t)cols;

    for (int x = 0; x <= 2; ++x) {
        if (x >= cols) {
            out_len[x] = 0;
            continue;
        }

        int len = 0;
        int remaining = cols - x;
        const int32_t *p = row + x;

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vbool32_t m_ne = __riscv_vmsne_vx_i32m1_b32(v, cur, vl);
            long first_ne = __riscv_vfirst_m_b32(m_ne, vl);

            if (first_ne < 0) {
                len += (int)vl;
                p += vl;
                remaining -= (int)vl;
            } else {
                len += (int)first_ne;
                break;
            }
        }

        out_len[x] = len;
    }
}
