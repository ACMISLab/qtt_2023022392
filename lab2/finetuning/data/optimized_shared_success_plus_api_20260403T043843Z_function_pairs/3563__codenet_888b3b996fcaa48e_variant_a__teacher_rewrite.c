/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3563
 * Dataset record id: teacher::codenet_888b3b996fcaa48e_variant_a::grounded_direct_v1
 * sample_id: codenet_888b3b996fcaa48e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int evaluate_strided_left_diagonal_pressure(
    const unsigned char *board,
    int n,
    const int *rows,
    const int *cols,
    int count,
    int step,
    int *pressure_out)
{
    int total = 0;

    if (board == 0 || rows == 0 || cols == 0 || n <= 0 || count <= 0) {
        return 0;
    }
    if (step <= 0) {
        step = 1;
    }

    for (int k = 0; k < count; ++k) {
        int r = rows[k];
        int c = cols[k];
        int local = 0;

        if (r < 0 || r >= n || c < 0 || c >= n) {
            if (pressure_out != 0) {
                pressure_out[k] = -1;
            }
            continue;
        }

        int weight = 1;
        for (int i = r - step, j = c - step; i >= 0 && j >= 0; i -= step, j -= step) {
            const unsigned char *cell = board + i * n + j;
            if (*cell != 0) {
                local += weight;
            }
            weight++;
        }

        weight = 1;
        for (int i = r + step, j = c - step; i < n && j >= 0; i += step, j -= step) {
            const unsigned char *cell = board + i * n + j;
            if (*cell != 0) {
                local += weight;
            }
            weight++;
        }

        if (pressure_out != 0) {
            pressure_out[k] = local;
        }

        total += local;
        if (local == 0 && board[r * n + c] != 0) {
            total -= 1;
        } else if (local > 3) {
            total += local - 3;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evaluate_strided_left_diagonal_pressure(
    const unsigned char *board,
    int n,
    const int *rows,
    const int *cols,
    int count,
    int step,
    int *pressure_out)
{
    int total = 0;

    if (board == 0 || rows == 0 || cols == 0 || n <= 0 || count <= 0) {
        return 0;
    }
    if (step <= 0) {
        step = 1;
    }

    for (int k = 0; k < count; ++k) {
        int r = rows[k];
        int c = cols[k];

        if (r < 0 || r >= n || c < 0 || c >= n) {
            if (pressure_out != 0) {
                pressure_out[k] = -1;
            }
            continue;
        }

        int local = 0;

        int up_cnt = (r < c ? r : c) / step;
        if (up_cnt > 0) {
            const unsigned char *p0 = board + (r - step) * n + (c - step);
            ptrdiff_t stride = -(ptrdiff_t)step * (ptrdiff_t)(n + 1);

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)up_cnt);
            vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);

            int off = 0;
            while (off < up_cnt) {
                size_t vl = __riscv_vsetvl_e8mf4((size_t)(up_cnt - off));
                vuint8mf4_t vcell = __riscv_vlse8_v_u8mf4(p0 + (ptrdiff_t)off * stride, stride, vl);
                vbool32_t m_nz = __riscv_vmsne_vx_u8mf4_b32(vcell, 0, vl);

                (void)__riscv_vsetvl_e32m1(vl);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t weights = __riscv_vadd_vx_u32m1(vid, (unsigned)(off + 1), vl);
                vuint32m1_t v0 = __riscv_vmv_v_x_u32m1(0, vl);
                vuint32m1_t contrib = __riscv_vmerge_vvm_u32m1(v0, weights, m_nz, vl);
                vacc = __riscv_vadd_vv_u32m1(vacc, contrib, vl);

                off += (int)vl;
            }

            (void)__riscv_vsetvl_e32m1(vlmax);
            vuint32m1_t v0 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t v_sum = __riscv_vredsum_vs_u32m1_u32m1(vacc, v0, vlmax);
            local += (int)__riscv_vmv_x_s_u32m1_u32(v_sum);
        }

        int down_cnt = ((n - 1 - r) < c ? (n - 1 - r) : c) / step;
        if (down_cnt > 0) {
            const unsigned char *p0 = board + (r + step) * n + (c - step);
            ptrdiff_t stride = (ptrdiff_t)step * (ptrdiff_t)(n - 1);

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)down_cnt);
            vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);

            int off = 0;
            while (off < down_cnt) {
                size_t vl = __riscv_vsetvl_e8mf4((size_t)(down_cnt - off));
                vuint8mf4_t vcell = __riscv_vlse8_v_u8mf4(p0 + (ptrdiff_t)off * stride, stride, vl);
                vbool32_t m_nz = __riscv_vmsne_vx_u8mf4_b32(vcell, 0, vl);

                (void)__riscv_vsetvl_e32m1(vl);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t weights = __riscv_vadd_vx_u32m1(vid, (unsigned)(off + 1), vl);
                vuint32m1_t v0 = __riscv_vmv_v_x_u32m1(0, vl);
                vuint32m1_t contrib = __riscv_vmerge_vvm_u32m1(v0, weights, m_nz, vl);
                vacc = __riscv_vadd_vv_u32m1(vacc, contrib, vl);

                off += (int)vl;
            }

            (void)__riscv_vsetvl_e32m1(vlmax);
            vuint32m1_t v0 = __riscv_vmv_v_x_u32m1(0, vlmax);
            vuint32m1_t v_sum = __riscv_vredsum_vs_u32m1_u32m1(vacc, v0, vlmax);
            local += (int)__riscv_vmv_x_s_u32m1_u32(v_sum);
        }

        if (pressure_out != 0) {
            pressure_out[k] = local;
        }

        total += local;
        if (local == 0 && board[r * n + c] != 0) {
            total -= 1;
        } else if (local > 3) {
            total += local - 3;
        }
    }

    return total;
}
