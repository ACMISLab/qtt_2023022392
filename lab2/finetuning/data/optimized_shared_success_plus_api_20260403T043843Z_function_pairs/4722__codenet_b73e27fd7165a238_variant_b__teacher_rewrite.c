/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4722
 * Dataset record id: teacher::codenet_b73e27fd7165a238_variant_b::grounded_direct_v1
 * sample_id: codenet_b73e27fd7165a238_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int accumulate_diagonal_threats(const int *board, int n, int *threat_map) {
    if (board == 0 || threat_map == 0 || n <= 0) {
        return -1;
    }

    int total_threats = 0;
    for (int row = 0; row < n; ++row) {
        int row_base = row * n;
        for (int col = 0; col < n; ++col) {
            int threats = 0;

            for (int i = row - 1, j = col - 1; i >= 0 && j >= 0; --i, --j) {
                threats += board[i * n + j] != 0;
            }
            for (int i = row - 1, j = col + 1; i >= 0 && j < n; --i, ++j) {
                threats += board[i * n + j] != 0;
            }
            for (int i = row + 1, j = col - 1; i < n && j >= 0; ++i, --j) {
                threats += board[i * n + j] != 0;
            }
            for (int i = row + 1, j = col + 1; i < n && j < n; ++i, ++j) {
                threats += board[i * n + j] != 0;
            }

            threat_map[row_base + col] = threats;
            total_threats += threats;
        }
    }

    return total_threats;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_diagonal_threats(const int *board, int n, int *threat_map)
{
    if (board == 0 || threat_map == 0 || n <= 0) {
        return -1;
    }

    const int diag_len = 2 * n - 1;
    int main_cnt[diag_len];
    int anti_cnt[diag_len];

    for (int i = 0; i < diag_len; ++i) {
        main_cnt[i] = 0;
        anti_cnt[i] = 0;
    }

    for (int r = 0; r < n; ++r) {
        int row_base = r * n;
        for (int c = 0; c < n; ++c) {
            int nz = (board[row_base + c] != 0);
            main_cnt[r + (n - 1) - c] += nz;
            anti_cnt[r + c] += nz;
        }
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    int main_row[n];
    for (int r = 0; r < n; ++r) {
        int base_idx = r + n - 1;
        for (int c = 0; c < n; ++c) {
            main_row[c] = main_cnt[base_idx - c];
        }

        int row_base = r * n;
        int c = 0;
        for (; c + (int)vl <= n; c += (int)vl) {
            vint32m1_t vmain = __riscv_vle32_v_i32m1((const int32_t *)(main_row + c), vl);
            vint32m1_t vanti = __riscv_vle32_v_i32m1((const int32_t *)(anti_cnt + r + c), vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vmain, vanti, vl);

            vint32m1_t vboard = __riscv_vle32_v_i32m1((const int32_t *)(board + row_base + c), vl);
            vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(vboard, 0, vl);
            vint32m1_t vsub = __riscv_vadd_vx_i32m1_m(mnz, vzero, 2, vl);
            vsum = __riscv_vsub_vv_i32m1(vsum, vsub, vl);

            __riscv_vse32_v_i32m1((int32_t *)(threat_map + row_base + c), vsum, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vsum, vl);
        }

        int rem = n - c;
        if (rem > 0) {
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vl);

            vint32m1_t vmain = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(main_row + c), vl);
            vint32m1_t vanti = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(anti_cnt + r + c), vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vmain, vanti, vl);

            vint32m1_t vboard = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(board + row_base + c), vl);
            vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(vboard, 0, vl);
            vint32m1_t vsub = __riscv_vadd_vx_i32m1_m(mnz, vzero, 2, vl);
            vsum = __riscv_vsub_vv_i32m1(vsum, vsub, vl);

            __riscv_vse32_v_i32m1_m(m, (int32_t *)(threat_map + row_base + c), vsum, vl);
            vacc = __riscv_vadd_vv_i32m1_m(m, vacc, vsum, vl);
        }
    }

    vint32m1_t vtotal = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int32_t total = 0;
    __riscv_vse32_v_i32m1(&total, vtotal, 1);
    return (int)total;
}
